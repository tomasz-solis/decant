import type { Metadata, Viewport } from "next";
import { Bricolage_Grotesque } from "next/font/google";
import type { ReactNode } from "react";
import { CellarProvider } from "./Store.tsx";
import "./globals.css";

const bricolage = Bricolage_Grotesque({ subsets: ["latin", "latin-ext"], axes: ["opsz"] });

export const metadata: Metadata = {
  title: "Decant",
  description: "Check a wine against the bottles you have had.",
  robots: { index: false },
  appleWebApp: { title: "Decant" },
};

export const viewport: Viewport = { themeColor: "#dcefe6", viewportFit: "cover" };

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={bricolage.className}>
      <body>
        <CellarProvider>{children}</CellarProvider>
      </body>
    </html>
  );
}
