// Opens a tooltip (a (?) icon's, a button's) on the left of what it's for when there's no
// room for it on the right (Panel always puts it right). Loaded once per page.
(function () {
  const WIDTH = 330;  // tooltips are at most 300px wide
  const hooked = new WeakSet();

  function targetOf(m) {
    // A TooltipIcon's tooltip names its icon; a widget's `description` tooltip has target
    // "auto", and its view knows the element it's attached to.
    if (m.target instanceof Element) return m.target;
    const view = window.Bokeh.index.find_one(m);
    return view && view.target instanceof Element ? view.target : null;
  }

  function place(m) {
    const el = targetOf(m);
    if (!el) return;
    const side = window.innerWidth - el.getBoundingClientRect().right < WIDTH ? "left" : "right";
    if (m.position !== side) m.position = side;
  }

  function hookAll() {
    if (!window.Bokeh || !window.Bokeh.index) return;
    for (const doc of window.Bokeh.documents)
      for (const m of doc.all_models) {
        if (m.type !== "Tooltip" || hooked.has(m)) continue;
        hooked.add(m);
        m.properties.visible.change.connect(() => { if (m.visible) place(m); });
      }
  }

  // Tooltips come and go with the widgets (tabs built later, rebuilt panels): hooked as they appear.
  setInterval(hookAll, 1000);
})();
