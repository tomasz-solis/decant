import type { MetadataRoute } from "next";

export const dynamic = "force-static";

/** Lets a phone or computer keep Decant as an app, with its own icon and no address bar. */
export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "Decant",
    short_name: "Decant",
    description: "Check a wine against the bottles you have had.",
    id: "/",
    start_url: "/",
    display: "standalone",
    background_color: "#dcefe6",
    theme_color: "#dcefe6",
    // The drawing keeps to the middle, so Android may cut it to any shape.
    icons: (["any", "maskable"] as const).flatMap((purpose) =>
      [192, 512].map((size) => ({ src: `/icon-${size}.png`, sizes: `${size}x${size}`, type: "image/png", purpose })),
    ),
  };
}
