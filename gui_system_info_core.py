"""The System Info tab's own values and what it publishes: the box's platform, CPU, memory and disk texts and the
control board's three text lines.

No NiceGUI here. `values` reads the texts from shared memory, --- for one that is empty. The dashboard is also the
program that WRITES the platform / CPU / memory / disk texts (nothing else in the stack does): `publish_static` once
when a page loads, `publish_slow` every `PUBLISH_SLOW_S` seconds — both through config/system_config.py. The drawing
code (nicegui_test.py today) owns the widgets and the timer.

The tab's cards (health, time, processes, restart, arms, versions, sound) are their own modules.

Checked by dummy_test_scripts/test_gui_readout_tabs_core.py against a recording of the page before the split.
"""
from config.system_config import publish_disk_info, publish_memory_info, publish_static_system_info

PUBLISH_SLOW_S = 5.0        # memory and disk move, but slowly


def values(shared) -> dict:
    """The tab's texts by name: the fifteen platform / CPU / memory / disk texts under their shared-memory names
    (`pi_model` ... `disk_usage`) and the control board's `cb_command`, `cb_status`, `cb_current_error`; --- for a
    text that is empty."""
    out = {}
    for name in ("pi_model", "platform_release", "kernel_version", "distro_name", "distro_version",
                 "cpu_processor", "cpu_architecture", "cpu_count",
                 "memory_size", "memory_used", "memory_usage",
                 "disk_device", "disk_size", "disk_used", "disk_usage"):
        out[name] = shared.system_info_shms[name].get() or "---"
    out["cb_command"] = shared.cb_command_.get() or "---"
    out["cb_status"] = shared.cb_status.get() or "---"
    out["cb_current_error"] = shared.cb_current_error.get() or "---"
    return out


def publish_static(shared) -> None:
    """Write every text once, when a page loads: the platform, CPU and disk device cannot change without a reboot;
    memory and disk get their first values."""
    publish_static_system_info(shared)
    publish_memory_info(shared)
    publish_disk_info(shared)


def publish_slow(shared) -> None:
    """Write the memory and disk texts again (every `PUBLISH_SLOW_S`): one virtual_memory() and one statvfs."""
    publish_memory_info(shared)
    publish_disk_info(shared)
