"use strict";
// Small SVG charts for the dashboard: stacked columns and lines, both with a hover tooltip.
// Series colors are CSS variables, so light and dark themes come from app.css.

const Charts = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const M = { top: 10, right: 12, bottom: 26, left: 58 };
  const registry = new Map();

  function svgEl(tag, attrs, style) {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
    if (style) Object.assign(el.style, style);
    return el;
  }

  // Top of the y axis: four ticks of a round step (1, 2, 2.5, 3, 4, 5, 6, 8 × 10^n).
  function niceMax(value) {
    if (!(value > 0)) return 1;
    const raw = value / 4;
    const exp = Math.pow(10, Math.floor(Math.log10(raw)));
    for (const step of [1, 2, 2.5, 3, 4, 5, 6, 8, 10]) {
      if (step * exp >= raw) return step * exp * 4;
    }
    return 40 * exp;
  }

  function shortKey(key) {
    const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(key);
    if (m) return `${Number(m[3])}/${Number(m[2])}`;
    const mm = /^(\d{4})-(\d{2})$/.exec(key);
    if (mm) return `${Number(mm[2])}/${mm[1].slice(2)}`;
    return key;
  }

  function tooltipFor(container) {
    let tip = container.querySelector(".tooltip");
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "tooltip";
      tip.hidden = true;
      container.appendChild(tip);
    }
    return tip;
  }

  function showTip(container, tip, x, title, rows) {
    tip.replaceChildren();
    const head = document.createElement("div");
    head.className = "t-title";
    head.textContent = title;
    tip.appendChild(head);
    for (const row of rows) {
      const line = document.createElement("div");
      line.className = "t-row";
      const name = document.createElement("span");
      if (row.color) {
        const sw = document.createElement("i");
        sw.style.background = row.color;
        name.appendChild(sw);
      }
      name.appendChild(document.createTextNode(row.name));
      const val = document.createElement("b");
      val.textContent = row.value;
      line.append(name, val);
      tip.appendChild(line);
    }
    tip.hidden = false;
    const width = container.clientWidth;
    const tipWidth = tip.offsetWidth;
    const left = x + 14 + tipWidth > width ? x - tipWidth - 14 : x + 14;
    tip.style.left = `${Math.max(0, left)}px`;
    tip.style.top = "6px";
  }

  function frame(el, opts, maxValue) {
    el.replaceChildren();
    el.style.position = "relative";
    const width = Math.max(280, el.clientWidth || 600);
    const height = opts.height || 240;
    const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "img" });
    if (opts.label) svg.setAttribute("aria-label", opts.label);
    const plotW = width - M.left - M.right;
    const plotH = height - M.top - M.bottom;
    const top = niceMax(maxValue);
    const y = (v) => M.top + plotH - (v / top) * plotH;
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const v = (top / ticks) * i;
      const yy = y(v);
      svg.appendChild(svgEl("line", { x1: M.left, x2: width - M.right, y1: yy, y2: yy, class: i ? "grid" : "axis" }));
      const t = svgEl("text", { x: M.left - 6, y: yy + 4, "text-anchor": "end" });
      t.textContent = (opts.axisFormat || opts.format)(v);
      svg.appendChild(t);
    }
    const n = opts.keys.length;
    const band = plotW / Math.max(1, n);
    const every = Math.max(1, Math.ceil(n / Math.max(1, Math.floor(plotW / 54))));
    opts.keys.forEach((key, i) => {
      if (i % every !== 0 && i !== n - 1) return;
      if (i === n - 1 && i % every !== 0 && (n - 1) % every < every / 2) return;
      const t = svgEl("text", { x: M.left + band * (i + 0.5), y: height - 8, "text-anchor": "middle" });
      t.textContent = shortKey(key);
      svg.appendChild(t);
    });
    el.appendChild(svg);
    return { svg, width, height, plotW, plotH, band, y, top };
  }

  function hover(el, f, opts, drawHover) {
    const tip = tooltipFor(el);
    const layer = svgEl("g");
    f.svg.appendChild(layer);
    opts.keys.forEach((key, i) => {
      const x = M.left + f.band * i;
      const hit = svgEl("rect", { x, y: M.top, width: f.band, height: f.plotH, class: "hit" });
      hit.addEventListener("mouseenter", () => {
        layer.replaceChildren();
        drawHover(layer, i, x);
        const rows = opts.series.map((s) => ({
          name: s.name,
          color: s.color,
          value: s.values[i] == null ? "–" : opts.format(s.values[i]),
        }));
        if (opts.total) {
          const sum = opts.series.reduce((acc, s) => acc + (s.values[i] || 0), 0);
          rows.push({ name: "Total", value: opts.format(sum) });
        }
        showTip(el, tip, x + f.band / 2, opts.titleFor ? opts.titleFor(key) : key, rows);
      });
      f.svg.appendChild(hit);
    });
    f.svg.addEventListener("mouseleave", () => {
      layer.replaceChildren();
      tip.hidden = true;
    });
  }

  function columns(el, opts) {
    registry.set(el, () => columns(el, opts));
    if (!opts.keys.length || opts.series.every((s) => s.values.every((v) => !v))) {
      empty(el, opts.emptyText);
      return;
    }
    const totals = opts.keys.map((_, i) =>
      opts.stacked === false
        ? Math.max(...opts.series.map((s) => s.values[i] || 0))
        : opts.series.reduce((acc, s) => acc + (s.values[i] || 0), 0)
    );
    const f = frame(el, opts, Math.max(...totals));
    const barW = Math.max(2, Math.min(36, f.band * 0.68));
    const bandLayer = svgEl("g");
    f.svg.appendChild(bandLayer);
    opts.keys.forEach((_, i) => {
      let base = 0;
      const x0 = M.left + f.band * i + (f.band - barW) / 2;
      opts.series.forEach((s) => {
        const v = s.values[i] || 0;
        if (v <= 0) return;
        const y0 = f.y(base);
        const y1 = f.y(base + v);
        const h = Math.max(1, y0 - y1 - (base > 0 ? 2 : 0));
        f.svg.appendChild(svgEl("rect", { x: x0, y: y1, width: barW, height: h, rx: Math.min(3, barW / 3) }, { fill: s.color }));
        base += v;
      });
    });
    hover(el, f, { ...opts, total: opts.total !== false && opts.series.length > 1 }, (layer, i, x) => {
      bandLayer.replaceChildren(svgEl("rect", { x, y: M.top, width: f.band, height: f.plotH, class: "hover-band" }));
    });
    f.svg.addEventListener("mouseleave", () => bandLayer.replaceChildren());
  }

  function lines(el, opts) {
    registry.set(el, () => lines(el, opts));
    const all = opts.series.flatMap((s) => s.values.filter((v) => v != null));
    if (!opts.keys.length || !all.length) {
      empty(el, opts.emptyText);
      return;
    }
    const f = frame(el, opts, Math.max(...all));
    const x = (i) => M.left + f.band * (i + 0.5);
    opts.series.forEach((s) => {
      let d = "";
      let pen = false;
      s.values.forEach((v, i) => {
        if (v == null) {
          pen = false;
          return;
        }
        d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${f.y(v).toFixed(1)}`;
        pen = true;
      });
      f.svg.appendChild(svgEl("path", { d, fill: "none", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, { stroke: s.color }));
      s.values.forEach((v, i) => {
        const lonely = v != null && s.values[i - 1] == null && s.values[i + 1] == null;
        if (lonely) f.svg.appendChild(svgEl("circle", { cx: x(i), cy: f.y(v), r: 3 }, { fill: s.color }));
      });
    });
    hover(el, f, { ...opts, total: false }, (layer, i) => {
      layer.appendChild(svgEl("line", { x1: x(i), x2: x(i), y1: M.top, y2: M.top + f.plotH, class: "axis" }));
      opts.series.forEach((s) => {
        const v = s.values[i];
        if (v == null) return;
        layer.appendChild(svgEl("circle", { cx: x(i), cy: f.y(v), r: 4.5, "stroke-width": 2 }, { fill: s.color, stroke: "var(--surface)" }));
      });
    });
  }

  function empty(el, text) {
    el.replaceChildren();
    const p = document.createElement("div");
    p.className = "empty";
    p.textContent = text || "No data in this window";
    el.appendChild(p);
  }

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      for (const [el, draw] of registry) {
        if (!el.isConnected) registry.delete(el);
        else if (el.offsetParent !== null) draw();
      }
    }, 150);
  });

  function redrawVisible(root) {
    for (const [el, draw] of registry) {
      if (!el.isConnected) registry.delete(el);
      else if (root.contains(el)) draw();
    }
  }

  return { columns, lines, redrawVisible };
})();
