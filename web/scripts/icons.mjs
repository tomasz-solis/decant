// Draws the home screen icons from app/icon.svg. Run in web/ after changing it: node scripts/icons.mjs
import sharp from "sharp";

const sizes = { "app/apple-icon.png": 180, "public/icon-192.png": 192, "public/icon-512.png": 512 };
for (const [file, size] of Object.entries(sizes)) {
  await sharp("app/icon.svg", { density: 144 }).resize(size).png({ compressionLevel: 9 }).toFile(file);
}
