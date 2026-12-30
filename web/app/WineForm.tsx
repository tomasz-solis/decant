"use client";

import { useState, type FormEvent } from "react";
import { Drawing } from "./Drawing.tsx";
import { allWords, type Wine } from "./match.ts";
import { useTask } from "./useTask.ts";

const COLORS = ["White", "Red", "Rosé", "Orange"] as const;
const TEXTS = { name: "Name", producer: "Producer", vintage: "Year", region: "Region", grape: "Grape", smell: "Smell", taste: "Taste" };
const BODIES = ["Light", "Medium", "Full"] as const;
type Field = keyof typeof TEXTS;

const takeFocus = (heading: HTMLElement | null) => heading?.focus();

/** Correct what the AI, or either of you, filled in. Only the name is required. */
export function WineForm(props: { wine: Wine; action: string; onBack: () => void; onSave: (wine: Wine) => Promise<void> }) {
  const { wine } = props;
  const [texts, setTexts] = useState<Record<Field, string>>({
    name: wine.name,
    producer: wine.producer,
    vintage: String(wine.vintage ?? ""),
    region: wine.region,
    grape: wine.grape ?? "",
    smell: wine.smell ?? "",
    taste: wine.taste ?? "",
  });
  const [color, setColor] = useState(wine.color);
  const [body, setBody] = useState(wine.body);
  const [wrong, setWrong] = useState<Partial<Record<Field, string>>>({});
  const { busy, error, run } = useTask();

  function submit(event: FormEvent) {
    event.preventDefault();
    const [name, producer, year, region, grape, smell, taste] = (Object.keys(TEXTS) as Field[]).map((key) => texts[key].trim());
    const now = new Date().getFullYear();
    const found: typeof wrong = {};
    if (!allWords(name!).length) found.name = "Type the wine's name.";
    if (year && !(/^\d{4}$/.test(year) && Number(year) >= 1900 && Number(year) <= now)) {
      found.vintage = `Type a year from 1900 to ${now}, or leave it blank.`;
    }
    setWrong(found);
    const first = Object.keys(found)[0];
    if (first) return document.getElementById(first)?.focus();
    void run(() =>
      props.onSave({
        name: name!, producer: producer!, vintage: year ? Number(year) : null, color, region: region!, grape: grape || null,
        smell: smell || null, taste: taste || null, body,
      }),
    );
  }

  return (
    <form className="rate scene" data-wine={color ?? undefined} onSubmit={submit} noValidate>
      <div className="story short">
        <Drawing wine={{ ...wine, color }} />
        <h1 ref={takeFocus} tabIndex={-1}>
          Correct the details
        </h1>
      </div>
      <div className="fields">
        {(Object.keys(TEXTS) as Field[]).map((key) => (
          <div key={key}>
            <label htmlFor={key}>{TEXTS[key]}</label>
            <input
              id={key}
              value={texts[key]}
              onChange={(event) => setTexts({ ...texts, [key]: event.target.value })}
              inputMode={key === "vintage" ? "numeric" : undefined}
              maxLength={key === "vintage" ? 4 : 200}
              autoComplete="off"
              aria-invalid={Boolean(wrong[key])}
              aria-describedby={wrong[key] ? `${key}-error` : undefined}
            />
            {wrong[key] && (
              <p id={`${key}-error`} className="error" role="alert">
                {wrong[key]}
              </p>
            )}
          </div>
        ))}
      </div>
      <fieldset>
        <legend>Colour</legend>
        <div className="tags">
          {COLORS.map((one) => (
            <label key={one} className="pick swatch" data-wine={one}>
              <input type="radio" name="color" checked={color === one} onChange={() => setColor(one)} />
              {one}
            </label>
          ))}
        </div>
      </fieldset>
      <fieldset>
        <legend>Body</legend>
        <div className="tags">
          {BODIES.map((one) => (
            <label key={one} className="pick">
              <input type="radio" name="body" checked={body === one} onChange={() => setBody(one)} />
              {one}
            </label>
          ))}
        </div>
      </fieldset>
      <button type="button" className="plain" onClick={props.onBack}>
        Back without changes
      </button>
      <div className="actions">
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <button type="submit" className="main" aria-disabled={busy}>
          {busy ? "Saving" : props.action}
        </button>
      </div>
    </form>
  );
}
