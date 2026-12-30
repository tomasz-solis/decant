import type { Metadata } from "next";
import { Cellar } from "./Cellar.tsx";

export const metadata: Metadata = { title: "Cellar | Decant" };

export default function Page() {
  return <Cellar />;
}
