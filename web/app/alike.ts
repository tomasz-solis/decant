/** How alike two wines are, from facts about taste, making, age and origin. See docs/SIMILARITY.md. */

export type Aroma =
  | "citrus" | "stone fruit" | "tropical" | "red fruit" | "black fruit" | "dried fruit" | "flowers"
  | "herbs" | "spice" | "smoke" | "earth" | "leather" | "nuts" | "salt or stone";

/** A missing fact is unknown and is never guessed. Scales run from 1 (low) to 5 (high). */
export type Facts = {
  color: "White" | "Red" | "Rosé" | "Orange";
  sparkling: boolean;
  fortified: boolean;
  sweet: boolean;
  aromas?: Aroma[];
  body?: number;
  acidity?: number;
  tannin?: number;
  alcohol?: number;
  oak?: { wood: "none" | "old" | "new"; months: number };
  skins?: "none" | "short" | "long" | "carbonic";
  leesMonths?: number;
  flor?: boolean;
  lowIntervention?: boolean;
  /** Years between harvest and drinking. */
  age?: number;
  grapes?: string[];
  producer?: string;
  /** 1 is cool, 3 is warm. */
  climate?: number;
  region?: string;
  soil?: string;
  /** Facts that are only typical for this style. They count for half. */
  typical?: string[];
};

export type Group = "taste" | "making" | "age" | "origin";

/** Fewer comparable points than this means the app knows too little. */
export const ENOUGH = 50;

const near = (range: number) => (a: number, b: number) => Math.max(0, 1 - Math.abs(a - b) / range);
const equal = <T>(a: T, b: T) => Number(a === b);
// ponytail: related grapes count as different. Add a family table if the closest pairs look wrong.
const shared = (a: string[], b: string[]) =>
  new Set(a).intersection(new Set(b)).size / (new Set(a).union(new Set(b)).size || 1);
const WOOD = { none: 0, old: 1, new: 2 };

type Line = {
  [K in keyof Facts]-?: [K, Group, number, (a: NonNullable<Facts[K]>, b: NonNullable<Facts[K]>) => number];
}[keyof Facts];
type Oak = NonNullable<Facts["oak"]>;

const oak = (a: Oak, b: Oak) => (near(2)(WOOD[a.wood], WOOD[b.wood]) + near(18)(a.months, b.months)) / 2;

export const LINES: Line[] = [
  ["aromas", "taste", 15, shared],
  ["body", "taste", 8, near(4)],
  ["acidity", "taste", 7, near(4)],
  ["tannin", "taste", 7, near(4)],
  ["alcohol", "taste", 4, near(3)],
  ["sweet", "taste", 4, equal],
  ["oak", "making", 10, oak],
  ["skins", "making", 5, equal],
  ["leesMonths", "making", 4, near(12)],
  ["flor", "making", 4, equal],
  ["lowIntervention", "making", 2, equal],
  ["age", "age", 8, near(8)],
  ["grapes", "origin", 10, shared],
  ["producer", "origin", 5, equal],
  ["climate", "origin", 4, near(2)],
  ["region", "origin", 2, equal],
  ["soil", "origin", 1, equal],
];

const shade = (wine: Facts) => (wine.color === "Orange" ? "White" : wine.color);

/**
 * `score` runs from 0 to 1. `comparable` is how many of the 100 points both wines have facts for.
 * Null means the wines are too different in kind. `without` leaves one group out, for testing.
 */
export function alike(a: Facts, b: Facts, without?: Group): { score: number; comparable: number } | null {
  if (shade(a) !== shade(b) || a.sparkling !== b.sparkling || a.fortified !== b.fortified || a.sweet !== b.sweet) {
    return null;
  }
  let earned = 0;
  let comparable = 0;
  for (const [fact, group, points, likeness] of LINES) {
    const left = a[fact];
    const right = b[fact];
    if (group === without || left === undefined || right === undefined) continue;
    const weight = a.typical?.includes(fact) || b.typical?.includes(fact) ? points / 2 : points;
    earned += weight * (likeness as (x: unknown, y: unknown) => number)(left, right);
    comparable += weight;
  }
  return { score: comparable ? earned / comparable : 0, comparable };
}
