/* One shared eject control for txt2img / img2img. No Forge core edits. */
(() => {
    'use strict';
    const id = 'fdv_unload_top';
    const title = 'Unload models from VRAM + RAM';
    const tabs = ['txt2img', 'img2img'];
    const root = () => typeof gradioApp === 'function' ? gradioApp() : document;
    function backend(app) {
        for (const tab of tabs) {
            const el = app.querySelector('#' + tab + '_fdv_unload');
            const button = el && (el.matches('button') ? el : el.querySelector('button'));
            if (button && !button.disabled) return button;
        }
        return null;
    }
    function mount() {
        const app = root();
        if (!app || !backend(app)) return;
        const preset = app.querySelector('#forge_ui_preset');
        const checkpoint = app.querySelector('#setting_sd_model_checkpoint');
        let parent, before;
        // Both components are siblings in Forge Neo's checkpoint manager.
        if (preset && checkpoint && preset.parentElement === checkpoint.parentElement) {
            parent = checkpoint.parentElement;
            before = checkpoint;
        } else {
            // Fallback for different layouts: put the icon beside Generate.
            const generate = app.querySelector('#txt2img_generate');
            if (!generate || !generate.parentElement) return;
            parent = generate.parentElement;
            before = generate;
        }
        let control = app.querySelector('#' + id);
        if (!control) {
            control = document.createElement('button');
            control.id = id;
            control.type = 'button';
            control.textContent = '⏏️';
            control.title = title;
            control.setAttribute('aria-label', title);
            Object.assign(control.style, {
                display: 'inline-flex', alignItems: 'center', justifyContent: 'center',
                flex: '0 0 34px', width: '34px', minWidth: '34px', height: '34px',
                alignSelf: 'flex-end', marginBottom: '3px', padding: '0',
                borderRadius: '6px', fontSize: '17px', lineHeight: '1', cursor: 'pointer',
                border: '1px solid var(--button-secondary-border-color, #666)',
                background: 'var(--button-secondary-background-fill, transparent)',
                color: 'var(--button-secondary-text-color, inherit)'
            });
            control.addEventListener('click', () => {
                const target = backend(root());
                if (target) target.click();
            });
        }
        if (control.parentElement !== parent || control.nextElementSibling !== before) {
            parent.insertBefore(control, before);
        }
        // Keep real Gradio handlers mounted. Hide their rows only after the
        // top control exists, so there is still an icon if the UI layout differs.
        for (const tab of tabs) {
            const row = app.querySelector('#' + tab + '_fdv_unload_row');
            if (row && row.style.display !== 'none') row.style.display = 'none';
        }
    }
    if (typeof onUiLoaded === 'function') onUiLoaded(mount);
    if (typeof onUiUpdate === 'function') onUiUpdate(mount);
    mount();
})();
