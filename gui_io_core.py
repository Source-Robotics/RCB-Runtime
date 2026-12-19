"""The I/O tab's values: the box's inputs, outputs, E-stop channels, general pins, buttons and LEDs, as the dashboard
shows them.

No NiceGUI here, and nothing to send: the tab is read-only. Each signal is a text and what it MEANS
(gui_page_core.OK: on / healthy, OFF: off, FAULT: an E-stop channel that is triggered), never a colour. The drawing
code (nicegui_test.py today) owns the widgets and the colours — also that a lit LED is drawn amber.

The Hall sensor check on the same tab is its own module (gui_hall_check.py).

Checked by dummy_test_scripts/test_gui_readout_tabs_core.py against a recording of the page before the split.
"""
from data.shared_memory_index import (BUTTON1, BUTTON2, ESTOP_1, ESTOP_2, GPIO_1, GPIO_2, GPIO_3, GPIO_4,
                                      ISOLATED_INPUT_1, ISOLATED_INPUT_2, ISOLATED_INPUT_3, ISOLATED_OUTPUT_1,
                                      ISOLATED_OUTPUT_2, ISOLATED_OUTPUT_3, LED1, LED2)
from gui_page_core import FAULT, OFF, OK


def _level(value) -> dict:
    """An input, an output or a general pin: HIGH or LOW."""
    return {"text": "HIGH", "status": OK} if value else {"text": "LOW", "status": OFF}


def _estop(value) -> dict:
    """An E-stop channel. Active LOW: 0 means it is triggered."""
    return {"text": "OK", "status": OK} if value else {"text": "TRIGGERED", "status": FAULT}


def _button(value) -> dict:
    """One of the box's buttons. Active LOW (a pull-up): 0 means it is pressed."""
    return {"text": "OFF", "status": OFF} if value else {"text": "PRESSED", "status": OK}


def _led(value) -> dict:
    """One of the box's LEDs."""
    return {"text": "ON", "status": OK} if value else {"text": "OFF", "status": OFF}


def values(shared) -> dict:
    """Every signal of the tab by name -> {"text", "status"}: `in1`-`in3` and `out1`-`out3` (the isolated inputs and
    outputs), `estop1`, `estop2`, `gpio1`-`gpio4`, `button1`, `button2`, `led1`, `led2`."""
    states = shared.gpio_states
    return {
        "in1": _level(states[ISOLATED_INPUT_1]),
        "in2": _level(states[ISOLATED_INPUT_2]),
        "in3": _level(states[ISOLATED_INPUT_3]),
        "estop1": _estop(states[ESTOP_1]),
        "estop2": _estop(states[ESTOP_2]),
        "out1": _level(states[ISOLATED_OUTPUT_1]),
        "out2": _level(states[ISOLATED_OUTPUT_2]),
        "out3": _level(states[ISOLATED_OUTPUT_3]),
        "gpio1": _level(states[GPIO_1]),
        "gpio2": _level(states[GPIO_2]),
        "gpio3": _level(states[GPIO_3]),
        "gpio4": _level(states[GPIO_4]),
        "button1": _button(states[BUTTON1]),
        "button2": _button(states[BUTTON2]),
        "led1": _led(states[LED1]),
        "led2": _led(states[LED2]),
    }
