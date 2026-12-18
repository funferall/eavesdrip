// One Node process for the whole batch. Validate the JPEG source and the shipped GLB.
import fs from 'node:fs/promises';
import path from 'node:path';
import validator from 'gltf-validator';
import {NodeIO} from '@gltf-transform/core';
import {ALL_EXTENSIONS} from '@gltf-transform/extensions';
import {draco} from '@gltf-transform/functions';
import draco3d from 'draco3d';

const [dir,mode] = process.argv.slice(2);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({
  'draco3d.encoder': await draco3d.createEncoderModule(),
  'draco3d.decoder': await draco3d.createDecoderModule()
});
const results = {};
async function validate(bytes,uri) {
  const {issues} = await validator.validateBytes(bytes,{uri,maxIssues:50});
  if (issues.numErrors) throw new Error(uri + JSON.stringify(issues));
  return issues;
}
for (const file of (await fs.readdir(dir)).filter(f => f.endsWith('.glb')).sort()) {
  const name = path.join(dir,file);
  const input = await fs.readFile(name);
  const entry = results[file] = {sourceBytes:input.length,source:await validate(input,file)};
  if (mode === 'draco') {
    const doc = await io.readBinary(input);
    await doc.transform(draco({quantizePosition:18,quantizeTexcoord:16,quantizationVolume:'scene'}));
    const bytes = await io.writeBinary(doc);
    entry.compressed = await validate(bytes,file);
    // Khronos doesn't decode all extensions. Exercise the decoder separately.
    const decoded = await io.readBinary(bytes);
    if (decoded.getRoot().listMeshes().length !== doc.getRoot().listMeshes().length)
      throw new Error('Lost mesh: '+file);
    await fs.writeFile(name,bytes);
    entry.bytes=bytes.length;
  }
}
await fs.writeFile(path.join(dir,'validation.json'), JSON.stringify(results,null,2));
