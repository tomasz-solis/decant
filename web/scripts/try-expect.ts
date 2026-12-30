/**
 * Tests the expected score on your own ratings. Reads data/ and changes nothing.
 * Run in web/: node scripts/try-expect.ts
 */
import { record, replay } from "../app/expect.ts";
import { cellar, mean, off, ranking } from "./own-data.ts";

const { checked } = replay(cellar);
const usual = checked.map(({ score, average }) => [score, average] as [number, number]);
const { miss, averageMiss } = record(checked)!;
const guesses = checked.map(({ score, expected }) => [score, expected] as [number, number]);
console.log(`In the order you added them, ${checked.length} guesses:`);
console.log(`  expected score       off by ${miss.toFixed(2)}, ranking ${ranking(guesses).toFixed(2)}`);
console.log(`  always your average  off by ${averageMiss.toFixed(2)}, ranking ${ranking(usual).toFixed(2)}`);

const hidden = cellar.map((bottle) => {
  const rest = cellar.filter((one) => one !== bottle);
  return [bottle.rating!.score, replay(rest).expect(bottle)!, mean(rest.map((one) => one.rating!.score))] as const;
});
console.log(`Hiding one wine at a time, ${hidden.length} guesses:`);
console.log(`  expected score       off by ${off(hidden.map(([a, b]) => [a, b])).toFixed(2)}, ranking ${ranking(hidden.map(([a, b]) => [a, b])).toFixed(2)}`);
console.log(`  always your average  off by ${off(hidden.map(([a, , c]) => [a, c])).toFixed(2)}`);
const spread = hidden.map(([, b]) => b);
console.log(`  guesses run from ${Math.min(...spread).toFixed(1)} to ${Math.max(...spread).toFixed(1)}`);
