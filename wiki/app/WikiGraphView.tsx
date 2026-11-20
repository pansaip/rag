"use client";

import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import type { DocumentWiki } from "@/lib/api";

// A semantic graph of the document's *wiki articles*: each node is an actual
// article (the overview plus one per important concept), and an edge is an
// article's "see also" link to a related article. Rendered as SVG with a small
// force-directed layout (no external dependency). Interactions: drag a node to
// reposition, drag empty space to pan, wheel to zoom, click a node to open the
// article in the Articles view.

interface ArticleNode {
  key: string;
  label: string;
  overview: boolean;
  degree: number;
  sources: number;
  r: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  fixed?: boolean;
}

interface ArticleEdge {
  s: ArticleNode;
  t: ArticleNode;
}

const WIDTH = 1000;
const HEIGHT = 640;

function nodeRadius(degree: number): number {
  if (degree >= 6) return 16;
  if (degree >= 4) return 13;
  if (degree >= 2) return 10;
  return 8;
}

export function WikiGraphView({
  wiki,
  onOpenArticle,
}: {
  wiki: DocumentWiki;
  onOpenArticle: (articleId: string) => void;
}) {
  const model = useMemo(() => {
    const articles = wiki.articles;
    const nodes: ArticleNode[] = articles.map((article) => {
      const degree = article.links.length + article.backlinks.length;
      return {
        key: article.article_id,
        label: article.title || article.term || article.article_id,
        overview: article.overview,
        degree,
        sources: article.sources.length,
        r: nodeRadius(degree),
        x: 0,
        y: 0,
        vx: 0,
        vy: 0,
      };
    });
    const byKey = new Map(nodes.map((node) => [node.key, node]));
    const seen = new Set<string>();
    const edges: ArticleEdge[] = [];
    for (const article of articles) {
      const source = byKey.get(article.article_id);
      if (!source) continue;
      for (const targetId of article.links) {
        const target = byKey.get(targetId);
        if (!target) continue;
        const pairKey = article.article_id < targetId ? `${article.article_id}|${targetId}` : `${targetId}|${article.article_id}`;
        if (seen.has(pairKey)) continue;
        seen.add(pairKey);
        edges.push({ s: source, t: target });
      }
    }
    // Seed positions on a circle so the force step refines rather than scatters.
    const n = nodes.length;
    nodes.forEach((node, index) => {
      const angle = (index / Math.max(1, n)) * Math.PI * 2;
      const radius = 220 + (index % 4) * 18;
      node.x = WIDTH / 2 + Math.cos(angle) * radius;
      node.y = HEIGHT / 2 + Math.sin(angle) * radius;
    });
    return { nodes, edges };
  }, [wiki]);

  const [positions, setPositions] = useState<Map<string, { x: number; y: number }>>(() => new Map());
  const [view, setViewState] = useState({ tx: 0, ty: 0, scale: 1 });
  const [selected, setSelected] = useState<ArticleNode | null>(null);

  const viewRef = useRef(view);
  const alphaRef = useRef(1);
  const rafRef = useRef(0);
  const simRef = useRef<{ nodes: ArticleNode[]; edges: ArticleEdge[]; n: number } | null>(null);
  const dragRef = useRef<{
    kind: "node" | "pan";
    node?: ArticleNode;
    startX: number;
    startY: number;
    startTx: number;
    startTy: number;
  } | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  function setView(next: { tx: number; ty: number; scale: number }) {
    viewRef.current = next;
    setViewState(next);
  }

  useEffect(() => {
    simRef.current = { nodes: model.nodes, edges: model.edges, n: model.nodes.length };
    alphaRef.current = 1;
    setPositions(new Map(model.nodes.map((node) => [node.key, { x: node.x, y: node.y }])));
    setSelected(null);
    const start = performance.now();
    const loop = (now: number) => {
      const sim = simRef.current;
      if (!sim) return;
      const { nodes, edges, n } = sim;
      let alpha = alphaRef.current;
      if (alpha > 0.015) {
        const rep = 4200;
        for (let i = 0; i < n; i += 1) {
          for (let j = i + 1; j < n; j += 1) {
            const a = nodes[i];
            const b = nodes[j];
            let dx = a.x - b.x;
            let dy = a.y - b.y;
            let d2 = dx * dx + dy * dy;
            if (d2 < 0.01) {
              dx = Math.random() - 0.5;
              dy = Math.random() - 0.5;
              d2 = dx * dx + dy * dy;
            }
            const d = Math.sqrt(d2);
            const f = (rep * alpha) / d2;
            const fx = (dx / d) * f;
            const fy = (dy / d) * f;
            a.vx += fx;
            a.vy += fy;
            b.vx -= fx;
            b.vy -= fy;
          }
        }
        for (const edge of edges) {
          const a = edge.s;
          const b = edge.t;
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const d = Math.sqrt(dx * dx + dy * dy) || 1;
          const rest = 120;
          const f = (d - rest) * 0.03 * alpha;
          const fx = (dx / d) * f;
          const fy = (dy / d) * f;
          a.vx += fx;
          a.vy += fy;
          b.vx -= fx;
          b.vy -= fy;
        }
        for (const node of nodes) {
          node.vx += (WIDTH / 2 - node.x) * 0.0016 * alpha;
          node.vy += (HEIGHT / 2 - node.y) * 0.0016 * alpha;
        }
        for (const node of nodes) {
          if (node.fixed) {
            node.vx = 0;
            node.vy = 0;
            continue;
          }
          node.x += node.vx;
          node.y += node.vy;
          node.vx *= 0.85;
          node.vy *= 0.85;
        }
        alpha *= 0.98;
        alphaRef.current = alpha;
      }
      setPositions(new Map(nodes.map((node) => [node.key, { x: node.x, y: node.y }])));
      if (now - start < 2200 || alphaRef.current > 0.02 || dragRef.current?.kind === "node") {
        rafRef.current = requestAnimationFrame(loop);
      } else {
        rafRef.current = 0;
      }
    };
    cancelAnimationFrame(rafRef.current);
    rafRef.current = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
    };
  }, [model]);

  const toWorld = (clientX: number, clientY: number) => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect) return { x: 0, y: 0 };
    const { tx, ty, scale } = viewRef.current;
    return { x: (clientX - rect.left - tx) / scale, y: (clientY - rect.top - ty) / scale };
  };

  const nudgeSim = () => {
    alphaRef.current = Math.max(alphaRef.current, 0.4);
    if (!rafRef.current) {
      const start = performance.now();
      const loop = (now: number) => {
        const sim = simRef.current;
        if (!sim) return;
        let alpha = alphaRef.current;
        if (alpha > 0.015) {
          for (const node of sim.nodes) {
            node.vx += (WIDTH / 2 - node.x) * 0.0016 * alpha;
            node.vy += (HEIGHT / 2 - node.y) * 0.0016 * alpha;
            if (!node.fixed) {
              node.x += node.vx;
              node.y += node.vy;
              node.vx *= 0.85;
              node.vy *= 0.85;
            }
          }
          alpha *= 0.98;
          alphaRef.current = alpha;
        }
        setPositions(new Map(sim.nodes.map((node) => [node.key, { x: node.x, y: node.y }])));
        if (now - start < 2200 || alphaRef.current > 0.02 || dragRef.current?.kind === "node") {
          rafRef.current = requestAnimationFrame(loop);
        } else {
          rafRef.current = 0;
        }
      };
      rafRef.current = requestAnimationFrame(loop);
    }
  };

  useEffect(() => {
    const el = svgRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const v = viewRef.current;
      const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
      const next = Math.min(4, Math.max(0.3, v.scale * factor));
      const rect = el.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;
      setView({ scale: next, tx: cx - ((cx - v.tx) * next) / v.scale, ty: cy - ((cy - v.ty) * next) / v.scale });
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  const onPointerDown = (e: ReactPointerEvent<SVGSVGElement>) => {
    const world = toWorld(e.clientX, e.clientY);
    const nodes = simRef.current?.nodes ?? [];
    for (let i = nodes.length - 1; i >= 0; i -= 1) {
      const node = nodes[i];
      const pos = positions.get(node.key);
      if (!pos) continue;
      const dx = world.x - pos.x;
      const dy = world.y - pos.y;
      if (dx * dx + dy * dy <= (node.r + 6) ** 2) {
        node.fixed = true;
        setSelected(node);
        dragRef.current = { kind: "node", node, startX: world.x, startY: world.y, startTx: 0, startTy: 0 };
        (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
        nudgeSim();
        return;
      }
    }
    const v = viewRef.current;
    dragRef.current = { kind: "pan", startX: e.clientX, startY: e.clientY, startTx: v.tx, startTy: v.ty };
    (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
  };

  const onPointerMove = (e: ReactPointerEvent<SVGSVGElement>) => {
    const drag = dragRef.current;
    if (!drag) return;
    if (drag.kind === "node" && drag.node) {
      const world = toWorld(e.clientX, e.clientY);
      drag.node.x = world.x;
      drag.node.y = world.y;
      drag.node.vx = 0;
      drag.node.vy = 0;
      setPositions(new Map((simRef.current?.nodes ?? []).map((node) => [node.key, { x: node.x, y: node.y }])));
    } else {
      const v = viewRef.current;
      setView({ ...v, tx: drag.startTx + (e.clientX - drag.startX), ty: drag.startTy + (e.clientY - drag.startY) });
    }
  };

  const onPointerUp = () => {
    const drag = dragRef.current;
    if (drag?.kind === "node" && drag.node) drag.node.fixed = false;
    dragRef.current = null;
  };

  const scale = view.scale;
  const showLabels = scale >= 0.85;

  return (
    <div className="relative">
      {model.nodes.length === 0 ? (
        <div className="flex h-64 items-center justify-center rounded-xl border border-[#e7e8e2] bg-[#fafbfa] text-sm text-[#777a73]">
          No articles to graph yet.
        </div>
      ) : (
        <svg
          ref={svgRef}
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          className="h-auto w-full cursor-grab select-none rounded-xl border border-[#e7e8e2] bg-[#fafbfa] active:cursor-grabbing"
          style={{ touchAction: "none" }}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerLeave={onPointerUp}
        >
          <g transform={`translate(${view.tx} ${view.ty}) scale(${scale})`}>
            {model.edges.map((edge, index) => {
              const s = positions.get(edge.s.key);
              const t = positions.get(edge.t.key);
              if (!s || !t) return null;
              const active = selected && (edge.s === selected || edge.t === selected);
              return (
                <line
                  key={index}
                  x1={s.x}
                  y1={s.y}
                  x2={t.x}
                  y2={t.y}
                  stroke={active ? "#3a5a45" : "#cbd5cd"}
                  strokeWidth={active ? 2.2 : 1.1}
                  opacity={selected && !active ? 0.3 : 0.7}
                />
              );
            })}
            {model.nodes.map((node) => {
              const pos = positions.get(node.key);
              if (!pos) return null;
              const isSelected = selected === node;
              const related = selected
                ? model.edges.some((edge) => (edge.s === selected && edge.t === node) || (edge.t === selected && edge.s === node))
                : false;
              const dimmed = selected && !isSelected && !related;
              const fill = node.overview ? "#1f4b37" : "#3a6b4f";
              return (
                <g key={node.key} transform={`translate(${pos.x} ${pos.y})`} opacity={dimmed ? 0.3 : 1}>
                  <circle
                    r={node.r}
                    fill={fill}
                    stroke={isSelected ? "#123524" : "#ffffff"}
                    strokeWidth={isSelected ? 3 : 1.4}
                  />
                  {(showLabels || isSelected) && (
                    <text
                      y={node.r + 13}
                      textAnchor="middle"
                      className="answer-thai"
                      fill="#3a3d3a"
                      style={{ fontSize: 12, fontWeight: isSelected || node.overview ? 600 : 400, paintOrder: "stroke", stroke: "#ffffff", strokeWidth: 3 }}
                    >
                      {node.label.length > 24 ? `${node.label.slice(0, 24)}…` : node.label}
                    </text>
                  )}
                </g>
              );
            })}
          </g>
        </svg>
      )}

      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-[#8a8d86]">
        <span className="flex items-center gap-1.5"><span className="inline-block size-3 rounded-full bg-[#1f4b37]" /> Overview</span>
        <span className="flex items-center gap-1.5"><span className="inline-block size-3 rounded-full bg-[#3a6b4f]" /> Concept article (size = connections)</span>
        <span>{model.nodes.length} articles · {model.edges.length} links</span>
        <span className="text-[#a3a69e]">Drag a node to move · drag background to pan · scroll to zoom · click a node to open the article</span>
        <button
          type="button"
          onClick={() => { setView({ tx: 0, ty: 0, scale: 1 }); nudgeSim(); }}
          className="ml-auto rounded-md border border-[#d6ddd4] bg-white px-2 py-0.5 font-medium text-[#42604a] hover:bg-[#f5f8f4]"
        >
          Reset view
        </button>
      </div>

      {selected && (
        <div className="absolute right-3 top-3 max-w-[250px] rounded-xl border border-[#e1e5de] bg-white/95 p-3 shadow-lg backdrop-blur">
          <div className="flex items-start justify-between gap-2">
            <h4 className="answer-thai break-words text-sm font-semibold text-[#2f332f]">{selected.label}</h4>
            <button type="button" aria-label="Close details" onClick={() => setSelected(null)} className="shrink-0 rounded px-1 text-xs text-[#666a62] hover:bg-[#f3f4f0]">✕</button>
          </div>
          <p className="mt-1 text-[11px] text-[#858a82]">
            {selected.overview ? "Document overview" : "Concept"} · {selected.sources} source{selected.sources === 1 ? "" : "s"}
          </p>
          <button
            type="button"
            onClick={() => onOpenArticle(selected.key)}
            className="mt-2.5 w-full rounded-lg bg-[#244a36] px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-[#183b29]"
          >
            Open article
          </button>
        </div>
      )}
    </div>
  );
}
