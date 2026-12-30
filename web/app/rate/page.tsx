import type { Metadata } from "next";
import { Rate } from "./Rate.tsx";

export const metadata: Metadata = { title: "Rate a wine | Decant" };

export default function Page() {
  return <Rate />;
}
