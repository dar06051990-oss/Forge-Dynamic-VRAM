"""Residency-scoped QKV gather adapted from ComfyUI d88d77de, GPL-3.0-or-later."""
import weakref
import torch
import comfy_kitchen as ck
from comfy_aimdo.model_vbar import vbar_fault, vbar_signature_compare, vbar_unpin
from comfy_aimdo.torch import aimdo_to_tensor
from _forge_aimdo_native_storage import mark_dirty
from _forge_aimdo_weights import aligned
from _forge_aimdo_quantized import rebuild


def cat_gathered(tensors, gathered):
    """Concatenate quantized tensors laid out in order in gathered into one, in place.

    Per-row fields are concatenated; every other field and parameter must match and is
    shared. The codes are moved down over the earlier tensors' metadata, which is saved
    first and rewritten after the last codes, so the result is laid out exactly like
    interpret_gathered_like would lay out one tensor of the summed rows. Returns None
    when the tensors cannot be concatenated."""
    inner_tensors, ctx = tensors[0].__tensor_flatten__()
    rows = [t._params.orig_shape[0] for t in tensors]
    orig_shape = (sum(rows), *tensors[0]._params.orig_shape[1:])
    for t in tensors[1:]:
        if t._qdata.dtype!=tensors[0]._qdata.dtype or t._qdata.shape[1:]!=tensors[0]._qdata.shape[1:]:
            # W4 and W6 share a layout class; their packed row widths differ.
            return None
        other_inner, other_ctx = t.__tensor_flatten__()
        other_ctx["non_tensor_fields"]["orig_shape"] = (rows[0], *t._params.orig_shape[1:])
        if (other_inner != inner_tensors or other_ctx["layout_cls"] != ctx["layout_cls"]
                or other_ctx["non_tensor_fields"] != ctx["non_tensor_fields"]):
            return None
    fields = {}
    for attr in inner_tensors[1:]:
        values = [getattr(t, attr) for t in tensors]
        if all(v.ndim > 0 and v.shape[0] == n and v.shape[1:] == values[0].shape[1:] and v.dtype == values[0].dtype for v, n in zip(values, rows)):
            fields[attr] = torch.cat(values)
        elif all(torch.equal(v, values[0]) for v in values[1:]):
            fields[attr] = values[0].clone()
        else:
            return None

    needed = aligned(sum(t._qdata.nbytes for t in tensors)) + sum(aligned(value.nbytes) for value in fields.values())
    if needed > gathered.nbytes:
        return None
    offset = 0
    for t in tensors:
        qdata = t._qdata
        if qdata.data_ptr() < gathered.data_ptr() + offset:
            raise RuntimeError("Tensors must sit in order within gathered")
        ck.memmove(gathered[offset:offset + qdata.nbytes], qdata.view(torch.uint8).view(-1))
        offset += qdata.nbytes
    qdata = tensors[0]._qdata
    actuals = {"_qdata": gathered[:offset].view(qdata.dtype).view(orig_shape[0], *qdata.shape[1:])}
    offset = aligned(actuals["_qdata"].nbytes)
    for attr, value in fields.items():
        actuals[attr] = gathered[offset:offset + value.nbytes].view(value.dtype).view(value.shape)
        actuals[attr].copy_(value)
        offset += aligned(value.nbytes)
    ctx["non_tensor_fields"]["orig_shape"] = orig_shape
    return type(tensors[0]).__tensor_unflatten__(actuals, ctx, 0, 0)



class ProjectionGroup:
    def __init__(self,layers,state,stream,pending,ring):
        self.layers=layers
        self.entries=[state.layers[layer][1] for layer in layers]
        self.stream=stream
        self.pending=pending
        self.ring=ring
        self.signatures=[]
        self.versions=[]
        self.rejected_versions=None
        self.weight=None
        self.ready=None
        self.held=[]
        self.results={}
        self.input=None
        self.originals=[]
        self.in_attention=False
        self.combinations=self.reuses=0

    def eligible(self):
        for layer,entry in zip(self.layers,self.entries):
            if (not entry['quant'] or entry['patches'] or layer.bias is not None
                    or layer.weight is not entry['original'] or layer.weight_function or layer.bias_function
                    or layer._forward_pre_hooks or layer._forward_hooks
                    or getattr(layer,'_full_precision_mm',False) or getattr(layer,'forge_force_cast_weights',False)
                    or layer.weight._layout_cls not in ('AsymW4A8Int8Layout','TensorWiseINT8Layout')
                    or getattr(layer.weight._params,'mma_packed',False)
                    or getattr(layer.weight._params,'transposed',False)):
                return False
        allocs=[entry['alloc'] for entry in self.entries]
        return all(a[0] is b[0] and a[1]+a[2]==b[1] for a,b in zip(allocs,allocs[1:]))

    def versions_now(self):
        return [tuple(t._version for t in entry['source'].values()) for entry in self.entries]

    def prepare(self):
        if self.ready is not None or not self.eligible():
            return
        versions=self.versions_now()
        if versions==self.rejected_versions:
            return
        compute=torch.cuda.current_stream(self.stream.device)
        self.stream.wait_stream(compute)
        sigs=[]
        try:
            for entry in self.entries:
                alloc=entry['alloc']
                self.pending.prepare(compute,alloc)
                sig=vbar_fault(alloc)
                if sig is None:
                    self.cancel()
                    return
                self.held.append(alloc)
                sigs.append(sig)
            with torch.cuda.stream(self.stream):
                if (self.weight is not None and versions==self.versions and
                        all(vbar_signature_compare(a,b) for a,b in zip(sigs,self.signatures))):
                    self.reuses+=1
                else:
                    self.weight=None
                    weights=[]
                    for layer,entry,sig in zip(self.layers,self.entries,sigs):
                        alloc=entry['alloc']
                        raw=aimdo_to_tensor(alloc,self.stream.device)
                        views={n:raw.narrow(0,start,size).view(dt).view(shape)
                               for n,(start,size,dt,shape) in entry['geometry'].items()}
                        offline=entry.get('offline')
                        reusable=(offline is not None and offline.valid and
                                  vbar_signature_compare(sig,entry['signature']) and
                                  all(n in entry['versions'] and entry['versions'][n][0]() is t and
                                      entry['versions'][n][1]==t._version for n,t in entry['source'].items()))
                        # The destructive gather invalidates the individual interpretation.
                        entry['signature']=None
                        weight=rebuild(layer.weight,views,type(layer.weight))
                        if not reusable:
                            self.ring().copy_resident(id(layer),entry['geometry'],entry['source'],
                                                      views,list(views),set(views))
                            for tensor in entry['source'].values():
                                mark_dirty(tensor)
                            if offline is not None:
                                offline.apply(layer,weight,weight)
                        if offline is not None:
                            offline.valid=False
                        weights.append(weight)
                    first=self.held[0]
                    target=aimdo_to_tensor((first[0],first[1],sum(a[2] for a in self.held)),self.stream.device)
                    self.weight=cat_gathered(weights,target)
                    if self.weight is None:
                        self.rejected_versions=versions
                    self.combinations+=int(self.weight is not None)
                self.signatures=sigs
                self.versions=versions
                self.ready=self.stream.record_event()
            if self.weight is None:
                self.cancel()
        except BaseException:
            self.stream.synchronize()
            self.weight=None
            self.cancel()
            raise

    def cancel(self):
        if self.ready is not None:
            torch.cuda.current_stream(self.stream.device).wait_event(self.ready)
        for alloc in self.held:
            self.pending.append(alloc,(self.weight,))
        self.held.clear()
        self.ready=None
        self.results.clear()
        self.input=None

    def projection(self,index,x,original):
        if index==0 and self.ready is None:
            self.prepare()
        if self.ready is not None and self.eligible() and self.versions_now()==self.versions:
            if index==0 and x.device==self.stream.device:
                torch.cuda.current_stream(x.device).wait_event(self.ready)
                output=torch.nn.functional.linear(x,self.weight.to(dtype=x.dtype))
                self.input=x
                self.results=dict(enumerate(output.split([layer.out_features for layer in self.layers],dim=-1)))
            if x is self.input and index in self.results:
                return self.results.pop(index)
        self.cancel()
        self.weight=None
        return original(x)

    def attach(self):
        for index,layer in enumerate(self.layers):
            previous=layer.__dict__.get('forward')
            original=layer.forward
            self.originals.append(previous)
            def forward(x,i=index,original=original):
                if not self.in_attention:
                    return original(x)
                return self.projection(i,x,original)
            self.entries[index]["projection_group"]=self
            layer.forward=forward

    def detach(self):
        self.cancel()
        for layer,previous in zip(self.layers,self.originals):
            if previous is None:
                layer.__dict__.pop('forward',None)
            else:
                layer.forward=previous
        self.weight=None


def install_groups(root,state,device,pending,ring):
    handles=[]
    groups=[]
    stream=None
    for model in root.modules():
        if type(model).__module__!='backend.nn.qwen21' or type(model).__name__!='QwenImage21Transformer2DModel':
            continue
        previous=None
        for block in model.transformer_blocks:
            attn=block.attn
            layers=(attn.to_q,attn.to_k,attn.to_v)
            if not all(layer in state.layers and state.layers[layer][1]['quant'] for layer in layers):
                previous=None
                continue
            if stream is None:
                stream=torch.cuda.Stream(device=device)
            group=ProjectionGroup(layers,state,stream,pending,ring)
            if not group.eligible():
                previous=None
                continue
            group.attach()
            groups.append(group)
            def enter(*args,g=group):
                g.in_attention=True
            def leave(*args,g=group):
                g.in_attention=False
                g.cancel()
            handles.append(attn.register_forward_pre_hook(enter))
            handles.append(attn.register_forward_hook(leave,always_call=True))
            if previous is not None:
                handles.append(previous.register_forward_pre_hook(lambda *args,g=group:g.prepare()))
            previous=block
        def cleanup(*args):
            for group in groups:
                group.cancel()
        handles.append(model.register_forward_hook(cleanup,always_call=True))
    return groups,handles

class BlockPrefetch:
    """Hold each successful fault until its operator consumes it or its block exits."""
    def __init__(self,layers,state,stream,pending,ring,source_fn):
        self.layers=layers
        self.state=state
        self.stream=stream
        self.pending=pending
        self.ring=ring
        self.source_fn=source_fn
        self.started=False
        self.fills=0
        self.consumed=0
        self.predicted=[]
        self.span=None
        self.span_signature=None
        self.owner_stream=None
        self.range_hits=0
        entries=[state.layers[layer][1] for layer in layers]
        if entries and not state.large and all(not e['quant'] and not e['patches'] and not e.get('online') for e in entries):
            allocs=[e['alloc'] for e in entries]
            if all(a[0] is b[0] and a[1]+a[2]==b[1] for a,b in zip(allocs,allocs[1:])):
                self.span=(*allocs[0][:2],sum(a[2] for a in allocs))

    def prepare(self):
        if self.started:
            return
        self.started=True
        compute=torch.cuda.current_stream(self.stream.device)
        copying=False
        try:
            if self.span_signature is not None:
                # ComfyUI fault_graph_blocks, also usable for eager Forge operators.
                self.pending.prepare(compute,self.span)
                sig=vbar_fault(self.span)
                if sig is not None:
                    try:
                        if vbar_signature_compare(sig,self.span_signature):
                            self.owner_stream=compute
                            self.range_hits+=1
                            return
                    finally:
                        if self.owner_stream is None:
                            vbar_unpin(self.span)
                self.span_signature=None
            for layer in self.layers:
                entry=self.state.layers[layer][1]
                alloc=entry['alloc']
                self.pending.prepare(compute,alloc)
                sig=vbar_fault(alloc)
                if sig is None:
                    if self.state.large:
                        sources=self.source_fn(entry,layer)
                        transfer=self.ring()
                        slot=transfer.stage(id(layer),entry['geometry'],entry.get('source_size',alloc[2]),sources,speculative=True)
                        if slot is not None:
                            self.predicted.append((transfer,slot,slot.ticket))
                            for tensor in sources.values():
                                mark_dirty(tensor)
                    continue
                entry['block_ticket']=(sig,None)
                # The held fault keeps the mapping stable until consumption.
                # The operator still validates the current Forge parameter and version.
                if vbar_signature_compare(sig,entry['signature']):
                    entry['signature']=sig
                    continue
                sources=self.source_fn(entry,layer)
                if not copying:
                    self.stream.wait_stream(compute)
                    copying=True
                with torch.cuda.stream(self.stream):
                    raw=aimdo_to_tensor(alloc,self.stream.device)
                    views=entry['views']
                    for n,(offset,size,dt,shape) in entry['geometry'].items():
                        views[n]=raw.narrow(0,offset,size).view(dt).view(shape)
                    entry['signature']=None
                    entry.pop('merged_float',None)
                    entry.pop('dense_version',None)
                    if entry.get('offline') is not None:
                        entry['offline'].valid=False
                    self.ring().copy_resident(id(layer),entry['geometry'],sources,views,list(sources),
                                              sources.keys()-entry['versions'].keys())
                    for name,tensor in sources.items():
                        entry['versions'][name]=(weakref.ref(tensor),tensor._version)
                        mark_dirty(tensor)
                    entry['signature']=sig
                    self.fills+=1
                    entry['block_ticket']=(sig,self.stream.record_event())
            # Snapshot only while every member is faulted and its views are valid.
            if self.span is not None and all('block_ticket' in self.state.layers[l][1] for l in self.layers):
                sig=vbar_fault(self.span)
                if sig is not None:
                    vbar_unpin(self.span)
                    self.span_signature=sig
        except BaseException:
            self.stream.synchronize()
            self.cancel()
            raise

    def cancel(self):
        if self.owner_stream is not None:
            # Protect all eager reads with one completion event on their owner stream.
            self.pending.prepare(self.owner_stream,self.span)
            self.owner_stream=None
            self.started=False
            self.pending.append(self.span,(self,))
            return
        for ring,slot,ticket in self.predicted:
            if slot.ticket is ticket:
                ring.cancel(slot)
        self.predicted.clear()
        for layer in self.layers:
            entry=self.state.layers[layer][1]
            ticket=entry.pop('block_ticket',None)
            if ticket is not None:
                if ticket[1] is not None:
                    torch.cuda.current_stream(self.stream.device).wait_event(ticket[1])
                self.pending.append(entry['alloc'],(layer,))
        self.started=False

    def detach(self):
        self.cancel()


def install_block_queues(root,state,device,pending,ring,source_fn,groups,handles):
    names={'backend.nn.qwen21':('transformer_blocks',),'backend.nn.qwen':('transformer_blocks',),
           'backend.nn.flux':('double_blocks','single_blocks'),'backend.nn.unet':('transformer_blocks',),
           'backend.nn.anima':('blocks',)}
    combined_layers={layer for group in groups for layer in group.layers}
    assigned=set(combined_layers)
    stream=None
    for parent in root.modules():
        units=[]
        blocks=[block for name in names.get(type(parent).__module__,())
                for block in getattr(parent,name,())]
        for block in blocks:
            layers=[layer for layer in block.modules() if layer in state.layers and layer not in assigned]
            if not layers:
                continue
            assigned.update(layers)
            if stream is None:
                stream=torch.cuda.Stream(device=device)
            unit=BlockPrefetch(layers,state,stream,pending,ring,source_fn)
            for layer in layers:
                state.layers[layer][1]['block_unit']=unit
            units.append((block,unit))
            groups.append(unit)
        for i,(block,unit) in enumerate(units):
            next_unit=units[i+1][1] if i+1<len(units) else None
            def prepare(*args,current=unit,following=next_unit):
                current.prepare()
                if following is not None:
                    following.prepare()
            handles.append(block.register_forward_pre_hook(prepare))
            handles.append(block.register_forward_hook(lambda *args,u=unit:u.cancel(),always_call=True))
        if units:
            def cancel(*args,units=units):
                for _,unit in units:
                    if unit.started:
                        unit.cancel()
            handles.append(parent.register_forward_hook(cancel,always_call=True))
