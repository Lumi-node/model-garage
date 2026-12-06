/* Tooltips for the figures. One shared element; the value leads, the label follows.
   Every value shown here is also in the figure's data table, so nothing depends on hover. */
(function () {
  var tip;

  function ensureTip() {
    if (tip && document.body.contains(tip)) return tip;
    tip = document.createElement("div");
    tip.className = "mg-tip";
    tip.setAttribute("role", "tooltip");
    tip.appendChild(document.createElement("b"));
    tip.appendChild(document.createElement("span"));
    document.body.appendChild(tip);
    return tip;
  }

  function show(mark, x, y) {
    var t = ensureTip();
    t.firstChild.textContent = mark.dataset.v || "";
    t.lastChild.textContent = mark.dataset.l || "";
    t.setAttribute("data-show", "");
    var w = t.offsetWidth, h = t.offsetHeight;
    var left = Math.min(Math.max(8, x - w / 2), window.innerWidth - w - 8);
    var top = y - h - 14;
    if (top < 8) top = y + 18;
    t.style.left = left + "px";
    t.style.top = top + "px";
  }

  function hide() {
    if (tip) tip.removeAttribute("data-show");
  }

  function bind() {
    document.querySelectorAll(".mgc-mark:not([data-bound])").forEach(function (mark) {
      mark.setAttribute("data-bound", "");
      mark.addEventListener("pointermove", function (e) { show(mark, e.clientX, e.clientY); });
      mark.addEventListener("pointerleave", hide);
      mark.addEventListener("focus", function () {
        var r = mark.getBoundingClientRect();
        show(mark, r.left + r.width / 2, r.top);
      });
      mark.addEventListener("blur", hide);
    });
  }

  // Bind now, and again whenever Material's instant navigation swaps the page in.
  // bind() skips marks it has already seen, so running it twice is harmless.
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", bind);
  else bind();
  if (window.document$ && window.document$.subscribe) window.document$.subscribe(bind);
  window.addEventListener("scroll", hide, { passive: true });
})();
