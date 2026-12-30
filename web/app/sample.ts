/** Made-up wines and ratings. The signed-in cellar and the AI lookup replace this file. */
import { overlap, type Bottle, type Wine } from "./match.ts";

export const CELLAR: Bottle[] = [
  {
    id: 1, name: "Luarmar Albariño", producer: "Adega Luarmar", vintage: 2022, color: "White", region: "Rías Baixas",
    grape: "Albariño",
    rating: { score: 9, liked: true, date: "2026-08-14" },
    waits: false,
  },
  {
    id: 2, name: "Brétema Albariño", producer: "Pazo Brétema", vintage: 2023, color: "White", region: "Rías Baixas",
    grape: "Albariño",
    rating: { score: 7.5, liked: true, date: "2026-10-03" },
    waits: false,
  },
  {
    id: 3, name: "Costa Néboa", producer: "Viña Néboa", vintage: 2021, color: "White", region: "Rías Baixas",
    grape: "Loureiro",
    rating: { score: 5, liked: false, date: "2026-05-22" },
    waits: false,
  },
  {
    id: 4, name: "Olmos Viejos", producer: "Bodega Tres Olmos", vintage: 2019, color: "Red", region: "Ribera del Duero",
    grape: "Tempranillo",
    rating: { score: 7, liked: true, date: "2026-02-07" },
    waits: false,
  },
  {
    id: 5, name: "Vallescura Nebbiolo", producer: "Cantina Vallescura", vintage: 2020, color: "Red", region: "Langhe",
    grape: "Nebbiolo", rating: null,
    waits: true,
  },
  {
    id: 6, name: "Marea Branca Albariño", producer: "Bodegas Marea", vintage: 2024, color: "White", region: "Rías Baixas",
    grape: "Albariño",
    rating: null,
    waits: true,
  },
  {
    id: 7, name: "Fonte Escura", producer: "Adega Fonte Escura", vintage: 2023, color: "White", region: "Valdeorras",
    grape: "Godello", rating: null,
    waits: false, saved: true,
  },
];

/** The wines the sample can look up: had, another year, new with close bottles, unrated, nothing close. */
export const SHOP: Wine[] = [
  { name: "Luarmar Albariño", producer: "Adega Luarmar", vintage: 2022, color: "White", region: "Rías Baixas", grape: "Albariño" },
  { name: "Olmos Viejos", producer: "Bodega Tres Olmos", vintage: 2021, color: "Red", region: "Ribera del Duero", grape: "Tempranillo" },
  { name: "Pedra Salgada Albariño", producer: "Adega Salgada", vintage: 2024, color: "White", region: "Rías Baixas", grape: "Albariño" },
  { name: "Vallescura Nebbiolo", producer: "Cantina Vallescura", vintage: 2020, color: "Red", region: "Langhe", grape: "Nebbiolo" },
  { name: "Steinhalde Riesling", producer: "Weingut Steinhalde", vintage: null, color: "White", region: "Mosel", grape: "Riesling" },
];

/** Stands in for the AI lookup. A photo always gives the third wine. Null means no wine was found. */
export async function lookUp(query: { name: string } | { photo: File }): Promise<Wine | null> {
  await new Promise((done) => setTimeout(done, 900));
  if ("photo" in query) return SHOP[2] ?? null;
  const ranked = SHOP.map((wine) => ({ wine, rank: overlap(wine.name, query.name) })).sort((a, b) => b.rank - a.rank);
  return ranked[0] && ranked[0].rank >= 0.5 ? ranked[0].wine : null;
}
