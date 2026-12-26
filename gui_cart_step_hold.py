"""The Cartesian step's hold, the browser's half (2026-12-26; the user: "add hold-to-repeat").

A step button (any element with the class `rcb-cart-step`, and `button_class`'s second class that says WHICH button)
tells the page when it goes down, every 0.2 s while it stays down, and when it comes up:

    rcb_cart_step_down    {turn, axis, sign}   the pointer went down on the button: one step now
    rcb_cart_step_alive   {turn, axis, sign}   still down (every ALIVE_MS)
    rcb_cart_step_up      {}                   released: the pointer came up, left the button or was cancelled, the
                                               window lost focus, the tab was hidden

gui_cart_step_core.py turns them into steps: one at the press, and — while the button has been down for
HOLD_REPEAT_AFTER_S and its keep-alives are no older than HOLD_ALIVE_S — the next step when the last has finished.
The keep-alives come from the BROWSER, not from a server timer, as the held joint jog's do (gui_jog_keepalive.py): a
lost release or a lost connection ends the repeating. Pointer events, so a touch screen holds a button the same way;
a long press's context menu is suppressed on these buttons (it would end the hold), and the buttons take no scroll
or text-selection gesture. A disabled button (the page greys the twelve while another client holds control) starts
nothing: the script looks, because a browser may deliver the pointer events of a disabled button.

Not run in a browser by any net (the robot's Pi has none): `test_gui_cart_step_core` checks the text of the script
against the names used here and in the core.
"""
from __future__ import annotations

ALIVE_MS = 200                       # the browser's keep-alive period while a button is down
CLASS = "rcb-cart-step"              # every step button carries it
DOWN, ALIVE, UP = "rcb_cart_step_down", "rcb_cart_step_alive", "rcb_cart_step_up"

JS = """<style>
.rcb-cart-step { touch-action: none; user-select: none; -webkit-user-select: none; -webkit-touch-callout: none; }
</style>
<script>
(function () {
  if (window.rcbCartStepHold) return;
  window.rcbCartStepHold = true;
  let timer = null, held = null;
  const which = (el) => {
    const m = /rcb-cs-([01])-([012])-([pm])/.exec(el.className);
    return m ? {turn: Number(m[1]), axis: Number(m[2]), sign: m[3] === 'p' ? 1 : -1} : null;
  };
  const stop = () => {
    if (timer) { clearInterval(timer); timer = null; }
    if (held) {
      held.removeEventListener('pointerleave', stop);
      held = null;
      emitEvent('rcb_cart_step_up', {});
    }
  };
  document.addEventListener('pointerdown', (e) => {
    const el = e.button === 0 && e.target.closest ? e.target.closest('.rcb-cart-step') : null;
    // a greyed button (another client holds control) does nothing: some browsers still deliver pointer events
    // for a disabled button, and a click on it was ignored before the hold
    const off = el && (el.disabled || el.classList.contains('disabled'));
    const button = el && !off ? which(el) : null;
    if (!button) return;
    stop();
    held = el;
    el.addEventListener('pointerleave', stop);
    emitEvent('rcb_cart_step_down', button);
    timer = setInterval(() => emitEvent('rcb_cart_step_alive', button), 200);
  }, true);
  for (const name of ['pointerup', 'pointercancel']) document.addEventListener(name, stop, true);
  document.addEventListener('contextmenu', (e) => {
    if (held && e.target.closest && e.target.closest('.rcb-cart-step')) e.preventDefault(); else stop();
  }, true);
  window.addEventListener('blur', stop);
  document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
})();
</script>"""


def button_class(turn, axis, sign) -> str:
    """The two classes of one step button: CLASS, and the one the script reads the button from
    (`rcb-cs-<turn 0/1>-<axis 0/1/2>-<p/m>`)."""
    return f"{CLASS} rcb-cs-{1 if turn else 0}-{int(axis)}-{'p' if sign > 0 else 'm'}"


def install(on_down, on_alive, on_up):
    """On this page: the script, and its three events passed to on_down(e) / on_alive(e) / on_up(e) (e.args: what
    the script sent)."""
    from nicegui import ui
    ui.add_body_html(JS)
    ui.on(DOWN, on_down)
    ui.on(ALIVE, on_alive)
    ui.on(UP, on_up)
