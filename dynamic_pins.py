"""Read-only dynamic pin pools adapted from ComfyUI d88d77de (GPL-3.0-or-later)."""
from time import perf_counter
import bisect
from contextlib import contextmanager
import weakref
import os
import psutil
import torch
import comfy_aimdo.host_buffer
import comfy_aimdo.torch
from _forge_aimdo_filebacking import copy_file

MIB = 1024**2
PIN_SUBSETS = ["weights", "patches"]
LOADED_PIN_SUBSETS = ["weights-loaded", "patches-loaded"]
FAST_PIN_SUBSETS = ["weights-fast", "patches-fast"]

def pin_eviction_tiers(loaded, evict_active):
    tiers = [
        (FAST_PIN_SUBSETS, False, False),
        (PIN_SUBSETS, False, None),
        (LOADED_PIN_SUBSETS, False, None),
        (FAST_PIN_SUBSETS, True, False),
        (LOADED_PIN_SUBSETS, True, None),
    ]
    if not loaded:
        tiers.append((PIN_SUBSETS, True, False))
        if evict_active:
            tiers.extend([
                (FAST_PIN_SUBSETS, False, True),
                (FAST_PIN_SUBSETS, True, True),
                (PIN_SUBSETS, True, True),
            ])
    return tiers

def registration_eviction_tiers(evict_active):
    subsets = PIN_SUBSETS + LOADED_PIN_SUBSETS
    tiers = [
        (FAST_PIN_SUBSETS, False, False, False),
        (subsets, False, False, True),
        (FAST_PIN_SUBSETS, True, False, False),
        (subsets, True, False, True),
    ]
    if evict_active:
        tiers.extend([
            (FAST_PIN_SUBSETS, False, True, False),
            (subsets, False, True, True),
            (FAST_PIN_SUBSETS, True, True, False),
            (subsets, True, True, True),
        ])
    return tiers


def _add_to_bucket(module, module_pin, buckets, size, priority):
    bucket = buckets.setdefault(size, [])
    entry = [-priority, 0, module]
    entry[1] = id(entry)
    bisect.insort(bucket, entry)
    module_pin["balancer_entry"] = entry

def _steal_pin(module, stack, buckets, size, priority, subset):
    if module._pin_state["writable"]:
        return False
    bucket = buckets.get(size)
    if bucket is None:
        return False

    while bucket and bucket[-1][-1] is None:
        bucket.pop()
    if not bucket:
        del buckets[size]
        return False

    if priority <= -bucket[-1][0]:
        return False

    # The victim's pin may still be the source of a queued copy, and the caller overwrites it next.
    victim = bucket[-1][-1]
    module_pin = module._pins[subset]
    victim_pin = victim._pins[subset]
    event = victim_pin.get("event")
    if event is not None:
        event.synchronize()
    bucket.pop()
    module_pin["pin"] = victim_pin["pin"]
    module_pin["registered"] = victim_pin["registered"]
    module_pin["stack_index"] = victim_pin["stack_index"]
    stack_index = module_pin["stack_index"]
    stack[stack_index] = (module, stack[stack_index][1])

    victim_pin["registered"] = False
    del victim_pin["pin"]
    del victim_pin["stack_index"]
    del victim_pin["balancer_entry"]
    for key in ("raw","event","versions"):
        victim_pin.pop(key,None)

    _add_to_bucket(module, module_pin, buckets, size, priority)
    return True

def get_pin(module, subset="weights"):
    pins = module.__dict__.get("_pins")
    module_pin = None if pins is None else pins.get(subset)
    pin = None if module_pin is None else module_pin.get("pin")
    if pin is None or module_pin["registered"]:
        return pin

    _, _, stack_split, pinned_size, *_ = module._pin_state[subset]
    size = pin.nbytes
    module.manager.ensure_pin_registerable(size)

    if module_pin.get("pin") is not pin:
        return None
    started=perf_counter()
    status=torch.cuda.cudart().cudaHostRegister(pin.data_ptr(), size, 1)
    module.state.measure('reregister' if status==0 else 'reregister_failed',size,started)
    if status != 0:
        module.manager.discard_cuda_async_error()
        return pin

    module_pin["registered"] = True
    stack_split[0] = max(stack_split[0], module_pin["stack_index"])
    module.manager.TOTAL_PINNED_MEMORY += size
    pinned_size[0] += size
    return pin

def pin_memory(module, subset="weights", size=None):
    pin_state = module._pin_state

    pin = get_pin(module, subset)
    if pin is not None:
        return

    pins = module.__dict__.setdefault("_pins", {})
    module_pin = pins.setdefault(subset, {})
    hostbuf, stack, stack_split, pinned_size, counter, buckets = pin_state[subset]
    if size is None:
        raise ValueError("Forge must supply the gathered layout size")
    if size == 0:
        return
    registerable_size = size
    loaded = subset.endswith("-loaded")
    fast = subset.endswith("-fast")
    priority = module_pin.get("balancer_priority")

    if priority is None:
        priority = int(f'{counter[0] & 65535:016b}'[::-1], 2)
        counter[0] += 1
        module_pin["balancer_priority"] = priority

    if (not module.manager.ensure_pin_budget(size, loaded=loaded) or
        not module.manager.ensure_pin_registerable(registerable_size, evict_active=not fast)):
        return _steal_pin(module, stack, buckets, size, priority, subset)

    for attempt in range(2):
        offset = hostbuf.size
        try:
            hostbuf.extend(size=size, register=False)
        except (MemoryError,RuntimeError):
            return _steal_pin(module, stack, buckets, size, priority, subset)
        try:
            pin = comfy_aimdo.torch.hostbuf_to_tensor(hostbuf)[offset:offset + size]
            pin.untyped_storage()._comfy_hostbuf = hostbuf
            started=perf_counter()
            status=torch.cuda.cudart().cudaHostRegister(pin.data_ptr(), size, 1)
            module.state.measure('register' if status==0 else 'register_failed',size,started)
            if status == 0:
                break
        except BaseException:
            hostbuf.truncate(offset, do_unregister=False)
            raise
        module.manager.discard_cuda_async_error()
        del pin
        hostbuf.truncate(offset, do_unregister=False)
        if attempt == 0:
            module.manager.free_registrations(size, evict_active=not fast)
    else:
        return _steal_pin(module, stack, buckets, size, priority, subset)

    module_pin["pin"] = pin
    if pin_state["writable"]:
        module._pin_subset = subset
    stack.append((module, offset))
    module_pin["registered"] = True
    module_pin["stack_index"] = len(stack) - 1
    stack_split[0] = max(stack_split[0], module_pin["stack_index"])
    module.manager.TOTAL_PINNED_MEMORY += size
    pinned_size[0] += size
    _add_to_bucket(module, module_pin, buckets, size, priority)
    return True



class ModelPins:
    def __init__(self, device, model_size, manager):
        self.device = device
        self.manager = manager
        self.capacity = 2 * min(model_size, manager.max_registered)
        self.pools = {"writable": False}
        self.modules = {}
        self.metrics = {}
        self.label = ""
        self.active = False
        self.current_prompt = False

    def measure(self,event,size,started):
        data=self.metrics.setdefault(event,[0,0,0.0])
        data[0]+=1
        data[1]+=size
        data[2]+=perf_counter()-started

    def pool(self, subset):
        if subset not in self.pools:
            warm = (8 if subset.startswith("patches") else 64) * MIB
            owner = comfy_aimdo.host_buffer.HostBuffer(0, warm, self.capacity)
            self.pools[subset] = (owner, [], [-1], [0], [0], {})
        return self.pools[subset]

    def reclaim(self, wanted, subsets, registrations, reason="budget"):
        freed = 0
        for subset in subsets:
            if subset not in self.pools:
                continue
            owner, stack, split, registered, _, buckets = self.pools[subset]
            while stack and freed < wanted:
                index = split[0] if registrations else len(stack)-1
                if index < 0:
                    break
                module, offset = stack[index]
                pin = module._pins[subset]
                size = pin["pin"].nbytes
                if registrations:
                    split[0] -= 1
                    if not pin["registered"]:
                        continue
                started=perf_counter()
                event = pin.get("event")
                if event is not None:
                    event.synchronize()
                if pin["registered"]:
                    if torch.cuda.cudart().cudaHostUnregister(pin["pin"].data_ptr()) != 0:
                        self.manager.discard_cuda_async_error()
                        if registrations:
                            self.measure("unregister_failed",size,started)
                            continue
                        raise RuntimeError("Could not safely release AIMDO pin")
                    registered[0] -= size
                    self.manager.TOTAL_PINNED_MEMORY -= size
                    pin["registered"] = False
                if not registrations:
                    owner.truncate(offset, do_unregister=False)
                    stack.pop()
                    split[0] = min(split[0],len(stack)-1)
                    pin["balancer_entry"][-1] = None
                    module._pins[subset] = {"balancer_priority": pin["balancer_priority"]}
                    pin.clear()
                    if not stack:
                        buckets.clear()
                self.measure(("unregister_" if registrations else "destroy_")+reason,size,started)
                freed += size
        return freed


class DynamicPins:
    def __init__(self):
        total = psutil.virtual_memory().total
        self.headroom = int(min(10*1024*MIB,max(2048*MIB,total*.10)))
        self.max_registered = int(total * 0.40)
        self.TOTAL_PINNED_MEMORY = 0
        self.models = weakref.WeakKeyDictionary()
        self.modules = weakref.WeakValueDictionary()
        self.frames = []
        self.denoisers = []
        self.phase = ()
        self.generation_number = 0
        self.hits = self.loads = self.file_reads = 0
        self.unregistered = self.destroyed = 0

    @property
    def bytes(self):
        return sum(pool[0].size for devices in self.models.values() for state in devices.values()
                   for name,pool in state.pools.items() if name != "writable")

    @staticmethod
    def discard_cuda_async_error():
        # Consume a failed CUDA runtime registration before the next Torch operation.
        try:
            a = torch.ones(1, device='cuda', dtype=torch.uint8)
            a.add_(1)
            torch.cuda.synchronize()
        except RuntimeError:
            pass

    def bind(self, root, device, keys, model_size):
        devices = self.models.setdefault(root,{})
        if device not in devices:
            state = ModelPins(device, model_size, self)
            state.label=f"{type(root).__name__}@{id(root):x}/{device}"
            devices[device] = state
            state.finalizer = weakref.finalize(root, self.dispose, state)
            state.finalizer.atexit = False
        state = devices[device]
        for key in keys:
            if key not in state.modules:
                module = LayerPins()
                module.manager, module.device, module._pin_state = self, device, state.pools
                module.state = state
                module._pins = {}
                state.modules[key] = module
                self.modules[key] = module
        if self.frames:
            self.frames[-1].add(root)
            state.current_prompt = True
        return state

    def dispose(self,state):
        state.reclaim(float("inf"), PIN_SUBSETS+LOADED_PIN_SUBSETS+FAST_PIN_SUBSETS, False,"retire")
        self.emit_metrics(state)
        for key,module in state.modules.items():
            if self.modules.get(key) is module:
                self.modules.pop(key,None)
        state.modules.clear()
        state.pools.clear()

    def release(self,root,device):
        devices = self.models.get(root,{})
        state = devices.pop(device,None)
        if state is not None:
            state.finalizer.detach()
            self.dispose(state)

    @contextmanager
    def generation(self, roots, denoiser=None):
        self.flush_metrics()
        if not self.frames:
            self.generation_number+=1
        frame = set(roots)
        previous = {state for devices in self.models.values() for state in devices.values() if state.active}
        self.frames.append(frame)
        self.denoisers.append(denoiser)
        self.refresh_prompt()
        try:
            yield
        finally:
            try:
                for devices in self.models.values():
                    for state in devices.values():
                        state.active = len(self.frames)>1 and state in previous
                self.boundary_pressure()
                if len(self.frames)==1:
                    for devices in self.models.values():
                        for state in devices.values():
                            state.reclaim(float("inf"),["patches","patches-loaded","patches-fast"],False,"generation_end")
                self.flush_metrics()
            finally:
                self.frames.pop()
                self.denoisers.pop()
                if self.frames:
                    self.frames[-1].update(frame)
                self.refresh_prompt()

    def refresh_prompt(self):
        for root,devices in self.models.items():
            for state in devices.values():
                state.current_prompt = any(root in frame for frame in self.frames)

    def emit_metrics(self,state):
        if state.metrics:
            summary="; ".join(f"{name}={n} calls/{size/MIB:.1f} MiB/{duration*1000:.1f} ms"
                              for name,(n,size,duration) in state.metrics.items())
            print(f"[Forge Dynamic VRAM] Pin operations gen={self.generation_number} phase={self.phase} model={state.label}: {summary}")
            state.metrics.clear()

    def flush_metrics(self):
        for devices in self.models.values():
            for state in devices.values():
                self.emit_metrics(state)

    def activate(self, roots, device):
        phase=tuple(sorted(f"{type(root).__name__}@{id(root):x}" for root in self.models if id(root) in roots))
        if self.phase!=phase:
            self.flush_metrics()
            self.phase=phase
        for root,devices in self.models.items():
            if device in devices:
                devices[device].active = id(root) in roots
                if devices[device].active and self.frames:
                    self.frames[-1].add(root)
                    devices[device].current_prompt = True

    def free_model_pins(self,size,subsets,current_prompt,active,registrations=False,reason="host_budget"):
        freed = 0
        for devices in list(self.models.values()):
            for state in devices.values():
                if freed >= size:
                    return freed
                if state.current_prompt == current_prompt and (active is None or state.active == active):
                    amount = state.reclaim(size-freed,subsets,registrations,reason)
                    if registrations:
                        self.unregistered += amount
                    else:
                        self.destroyed += amount
                    freed += amount
        return freed

    def free_pins(self,size,evict_active=False,loaded=False,reason="host_budget"):
        freed = 0
        for subsets,prompt,active in pin_eviction_tiers(loaded,evict_active):
            freed += self.free_model_pins(size-freed,subsets,prompt,active,reason=reason)
        return freed

    def host_shortfall(self,size):
        return size + max(self.headroom//2,2048*MIB) - psutil.virtual_memory().available

    def can_duplicate_resident(self,size):
        return self.TOTAL_PINNED_MEMORY+size<=self.max_registered and self.host_shortfall(size)<=0

    def ensure_pin_budget(self,size,loaded=False):
        shortage = self.host_shortfall(size)
        return shortage <= 0 or self.free_pins(shortage+256*MIB,loaded=loaded) >= shortage

    def boundary_pressure(self):
        available = psutil.virtual_memory().available
        shortage = self.headroom - available
        if shortage <= 0:
            return
        reclaim = True
        if os.name == 'nt' and available >= 512*MIB:
            try:
                reclaim = psutil.swap_memory().percent >= 5
            except RuntimeError as exc:
                if 'PdhAddEnglishCounterW' not in str(exc):
                    raise
                # The paging counter is unavailable. Use the measured RAM shortage.
                pass
        if reclaim:
            self.free_pins(shortage+512*MIB,reason="boundary_pressure")

    def free_registrations(self,shortfall,evict_active=True):
        if shortfall <= 0:
            return True
        remaining = shortfall + 2048*MIB
        for subsets,prompt,active,registrations in registration_eviction_tiers(evict_active):
            remaining -= self.free_model_pins(remaining,subsets,prompt,active,registrations,"registration_budget")
        return remaining <= 2048*MIB

    def ensure_pin_registerable(self,size,evict_active=True):
        return self.free_registrations(self.TOTAL_PINNED_MEMORY+size-self.max_registered,evict_active)

    def lookup(self,key,sources,unchanged,subsets=("weights","weights-loaded"),allow_unregistered=False):
        module = self.modules.get(key)
        if module is None:
            return None
        for subset in subsets:
            entry = module._pins.get(subset,{})
            if "pin" in entry and unchanged(entry.get("versions",()),sources):
                pin = entry["pin"]
                if not (allow_unregistered and not entry["registered"]
                        and self.TOTAL_PINNED_MEMORY + pin.nbytes > self.max_registered):
                    pin = get_pin(module,subset)
                if pin is not None:
                    entry["raw"] = pin
                    entry["uploaded"] = False
                    self.hits += 1
                    return entry
        return None

    def get(self,key,geometry,size,sources,versions,unchanged,gpu=None,stream=None,priority=1,subset="weights"):
        subsets=(subset,) if subset.startswith("patches") else ("weights","weights-loaded")
        item = self.lookup(key,sources,unchanged,subsets,allow_unregistered=gpu is not None)
        if item is not None:
            return item
        module = self.modules.get(key)
        if module is None:
            return None
        try:
            pool = module.state.pool(subset)
        except (MemoryError,RuntimeError):
            return None
        if "pin" not in module._pins.get(subset,{}):
            pin_memory(module,subset=subset,size=size)
        entry = module._pins.get(subset,{})
        raw = entry.get("pin")
        if raw is None or raw.nbytes != size:
            return None
        if entry.get("event") is not None:
            entry["event"].synchronize()
        entry.pop("versions",None)
        offset = pool[1][entry["stack_index"]][1]
        try:
            for name,(start,n,dtype,shape) in geometry.items():
                dest = raw.narrow(0,start,n).view(dtype).view(shape)
                dest2 = gpu.narrow(0,start,n).view(dtype).view(shape) if gpu is not None else None
                if entry["registered"] and copy_file(sources[name],dest,host=pool[0],host_offset=offset+start,
                                                      stream=stream,destination2=dest2):
                    self.file_reads += 1
                else:
                    dest.copy_(sources[name])
                    if dest2 is not None:
                        dest2.copy_(dest,non_blocking=entry["registered"])
        except BaseException:
            if stream is not None:
                stream.synchronize()
            raise
        entry.update(raw=raw,versions=versions(sources),uploaded=gpu is not None,event=None)
        self.loads += 1
        return entry

    def stats(self):
        return (f'Dynamic pins: host={self.bytes/MIB:.1f} MiB, registered={self.TOTAL_PINNED_MEMORY/MIB:.1f} MiB, '
                f'unregistered={self.unregistered/MIB:.1f} MiB, pressure_destroyed={self.destroyed/MIB:.1f} MiB, '
                f'hits={self.hits}, loads={self.loads}, file_reads={self.file_reads}; '
                f'RAM available={psutil.virtual_memory().available/MIB:.0f} MiB')


class LayerPins:
    """Identity of one gathered Forge layer inside its model/device pool."""
