"""The Power & CB tab's values: what the control box's board reports over UART (the supervisor writes it to shared
memory), as the dashboard shows it.

No NiceGUI here, and nothing to send: the tab is read-only. Every value is a plain text; the board's states and its
error are shown as the numbers it reports, without a meaning. The drawing code (nicegui_test.py today) owns the
widgets.

Checked by dummy_test_scripts/test_gui_readout_tabs_core.py against a recording of the page before the split.
"""


def values(shared) -> dict:
    """The tab's twelve texts: the electrical readings with their units (`vbus1`, `vbus2` in mV, `current` in mA,
    `power` in W), the states as the board's numbers (`relay`, `precharge`, `brake_resistor`, `error`), and what the
    board says about itself (`hardware_version`, `software_version`, `batch_date`, `serial_number`)."""
    board = shared.control_board
    return {
        "vbus1": f"{int(board['cb_filtered_VBUS1_mV'][0])} mV",
        "vbus2": f"{int(board['cb_filtered_VBUS2_mV'][0])} mV",
        "current": f"{int(board['cb_filtered_Current_mA'][0])} mA",
        "power": f"{board['cb_power_usage'][0]:.1f} W",
        "relay": str(int(board["cb_relayState"][0])),
        "precharge": str(int(board["cb_PrechargeState"][0])),
        "brake_resistor": str(int(board["cb_BrakeResistorState"][0])),
        "error": str(int(board["cb_error_state"][0])),
        "hardware_version": str(int(board["cb_HARDWARE_VERSION"][0])),
        "software_version": str(int(board["cb_SOFTWARE_VERSION"][0])),
        "batch_date": str(int(board["cb_BATCH_DATE"][0])),
        "serial_number": str(int(board["cb_SERIAL_NUMBER"][0])),
    }
