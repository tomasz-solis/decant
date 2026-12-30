import { useId } from "react";
import type { Wine } from "./match.ts";

type Look = Pick<Wine, "name" | "producer" | "color">;

/** Mosaic tiles, 100 wide. Each shape covers less than half, so the wine's colour always leads. */
const SHAPES = [
  // Quarter circles
  "M50 0A50 50 0 0 1 0 50V0ZM50 100A50 50 0 0 1 100 50V100ZM100 22A22 22 0 0 1 78 0H100ZM0 78A22 22 0 0 1 22 100H0Z",
  // Ring
  "M50 4A46 46 0 0 1 50 96A46 46 0 0 1 50 4ZM50 22A28 28 0 0 0 50 78A28 28 0 0 0 50 22Z",
  // Corners
  "M0 0H40L0 40ZM100 0V40L60 0ZM100 100H60L100 60ZM0 100V60L40 100Z",
  // Half circles
  "M0 12A38 38 0 0 1 0 88ZM100 12A38 38 0 0 0 100 88Z",
  // Flower
  "M50 50Q50 0 0 0Q0 50 50 50ZM50 50Q100 50 100 0Q50 0 50 50ZM50 50Q50 100 100 100Q100 50 50 50ZM50 50Q0 50 0 100Q50 100 50 50Z",
  // Fan
  "M0 0H40A40 40 0 0 1 0 40ZM68 0H94A94 94 0 0 1 0 94V68A68 68 0 0 0 68 0Z",
];

/** Bottles, 100 wide and 340 high. `left` is where the straight side starts. */
const GLASS = {
  bordeaux: { left: 10, path: "M37 0H63V14H61V92C61 112 90 112 90 142V328Q90 340 78 340H22Q10 340 10 328V142C10 112 39 112 39 92V14H37Z" },
  burgundy: { left: 8, path: "M38 0H62V14H60V80C60 130 92 140 92 185V328Q92 340 80 340H20Q8 340 8 328V185C8 140 40 130 40 80V14H38Z" },
  flute: { left: 16, path: "M39 0H61V14H59V70C60 120 84 150 84 200V328Q84 340 72 340H28Q16 340 16 328V200C16 150 40 120 41 70V14H39Z" },
};
/** A drawing, not a fact about the wine: its colour and name choose the shape. */
const SHAPE_FOR = {
  White: ["flute", "burgundy"],
  Red: ["bordeaux", "burgundy"],
  Rosé: ["burgundy", "flute"],
  Orange: ["burgundy", "bordeaux"],
} as const;

/** A number that never changes for a wine, so it keeps its bottle and mosaic. */
const codeOf = (wine: Look) =>
  [...(wine.producer + wine.name)].reduce((sum, letter) => (sum * 31 + letter.codePointAt(0)!) % 9973, 51);

/** The wine's mosaic as a pattern of two by two tiles, in two shades. */
function Mosaic({ id, wine, size, x = 0, y = 0 }: { id: string; wine: Look; size: number; x?: number; y?: number }) {
  const code = codeOf(wine);
  return (
    <pattern id={id} x={x} y={y} width={size * 2} height={size * 2} patternUnits="userSpaceOnUse">
      <rect className="tile" width={size * 2} height={size * 2} />
      {[0, 1, 2, 3].map((n) => (
        <path
          key={n}
          className={n === 1 || n === 2 ? "light" : "shape"}
          d={SHAPES[code % SHAPES.length]}
          transform={`translate(${(n % 2) * size} ${(n >> 1) * size}) scale(${size / 100}) rotate(${n * 90} 50 50)`}
        />
      ))}
    </pattern>
  );
}

/** A wine as a bottle. Its label carries the mosaic, with a score below it, or your photo. */
export function Drawing({ wine, score, photo }: { wine: Look; score?: number | null; photo?: string | null }) {
  const id = useId();
  const code = codeOf(wine);
  const { left, path } = GLASS[SHAPE_FOR[wine.color ?? "White"][Math.floor(code / SHAPES.length) % 2]!];
  const width = 100 - left * 2;
  const tile = width / 3;
  const top = 200;
  const scored = score !== undefined && score !== null;
  const mosaic = scored ? tile * 2 : tile * 4;
  return (
    <svg
      className={wine.name ? "bottle" : "bottle blank"}
      data-wine={wine.color ?? undefined}
      viewBox="0 0 100 340"
      {...(photo ? { role: "img", "aria-label": "Your photo of the label" } : { "aria-hidden": true })}
    >
      <defs>
        <clipPath id={`${id}g`}>
          <path d={path} />
        </clipPath>
        <Mosaic id={`${id}m`} wine={wine} size={tile} x={left} y={top} />
      </defs>
      <g clipPath={`url(#${id}g)`}>
        <rect className="glass" width="100" height="340" />
        <rect className="cap" width="100" height="62" />
        <rect className="shine" x={left + 7} y="110" width="6" height="230" rx="3" />
        <rect className="paper" y={top - 4} width="100" height={mosaic + 8 + (scored ? 48 : 0)} />
        {photo ? (
          <image href={photo} x={left} y={top} width={width} height={mosaic} preserveAspectRatio="xMidYMid slice" />
        ) : (
          <rect x={left} y={top} width={width} height={mosaic} fill={`url(#${id}m)`} />
        )}
        {scored && (
          <text x="50" y={top + mosaic + 39} textAnchor="middle">
            {score}
          </text>
        )}
      </g>
    </svg>
  );
}

/** The front edge of the shelf under a bottle, in its mosaic. */
export function Edge({ wine }: { wine: Look }) {
  const id = useId();
  return (
    <svg className="edge" data-wine={wine.color ?? undefined} aria-hidden="true">
      <defs>
        <Mosaic id={id} wine={wine} size={20} />
      </defs>
      <rect width="100%" height="20" fill={`url(#${id})`} />
    </svg>
  );
}

/** A few bottles side by side, for the top of a screen. A phone shows the first four. */
export function Shelf({ wines = EVERY }: { wines?: Look[] }) {
  return (
    <div className="shelf" aria-hidden="true">
      {(wines.length ? wines : EVERY).slice(0, 10).map((wine, i) => (
        <div key={i}>
          <Drawing wine={wine} />
          <Edge wine={wine} />
        </div>
      ))}
    </div>
  );
}

/** One of each colour, for a screen that has no wines yet. */
const EVERY: Look[] = (["White", "Red", "Rosé", "Orange"] as const).map((color) => ({ name: color, producer: "", color }));

/** What stands on the shelf while you wait. */
export const BLANK: Look = { name: "", producer: "", color: null };
