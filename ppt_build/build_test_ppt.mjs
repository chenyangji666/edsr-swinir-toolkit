import fs from 'node:fs/promises';
import path from 'node:path';
import { Presentation, PresentationFile } from '@oai/artifact-tool';


async function readImageBlob(imagePath) {
  const bytes = await fs.readFile(imagePath);
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}


async function writeBlob(outputPath, blob) {
  await fs.writeFile(outputPath, new Uint8Array(await blob.arrayBuffer()));
}


function numericStem(fileName) {
  return Number.parseInt(path.basename(fileName, path.extname(fileName)), 10);
}


async function main() {
  const inputDir = path.resolve(process.env.EDSR_PPT_INPUT_DIR);
  const outputPptx = path.resolve(process.env.EDSR_PPT_OUTPUT);
  const renderDir = path.resolve(process.env.EDSR_PPT_RENDER_DIR);
  await fs.mkdir(path.dirname(outputPptx), { recursive: true });
  await fs.mkdir(renderDir, { recursive: true });

  const files = (await fs.readdir(inputDir))
    .filter((fileName) => fileName.toLowerCase().endsWith('.png'))
    .sort((left, right) => numericStem(left) - numericStem(right));
  if (files.length !== 30) {
    throw new Error(`Expected 30 PNG files, found ${files.length} in ${inputDir}`);
  }

  const presentation = Presentation.create({
    slideSize: { width: 1280, height: 720 },
  });

  for (const [index, fileName] of files.entries()) {
    const slide = presentation.slides.add();
    const imagePath = path.join(inputDir, fileName);
    slide.images.add({
      blob: await readImageBlob(imagePath),
      contentType: 'image/png',
      alt: `EDSR V2 benchmark slide ${index + 1}`,
      fit: 'cover',
      position: { left: 0, top: 0, width: 1280, height: 720 },
    });
  }

  for (const [index, slide] of presentation.slides.items.entries()) {
    const fileName = `slide-${String(index + 1).padStart(2, '0')}.png`;
    const rendered = await presentation.export({ slide, format: 'png', scale: 1 });
    await writeBlob(path.join(renderDir, fileName), rendered);
  }

  const montage = await presentation.export({ format: 'webp', montage: true, scale: 0.5 });
  await writeBlob(path.join(renderDir, 'montage.webp'), montage);

  const pptx = await PresentationFile.exportPptx(presentation);
  await pptx.save(outputPptx);
  await fs.writeFile(
    path.join(path.dirname(outputPptx), 'ppt_source_notes.txt'),
    `All 30 slide images are local user-provided benchmark derivatives from ${inputDir}.\nNo external claims or assets were added.\n`,
    'utf8',
  );
  console.log(JSON.stringify({ outputPptx, renderDir, slideCount: files.length }, null, 2));
}


main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
