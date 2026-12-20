import fs from "node:fs";
import { engine } from "../docs/engine.mjs";
const read = (name) =>
  JSON.parse(
    fs.readFileSync(new URL("../docs/" + name + ".json", import.meta.url)),
  );
const solver = engine(read("model"), read("solver"));
const rows = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(
  JSON.stringify(
    rows.map((x) => {
      const { pitches, J } = solver.solve(x);
      const designs = solver.design(pitches);
      return {
        pitches,
        jacobian: J.map((row) => [...row]),
        designs: designs.map((d) => d.x),
        histories: designs.map((d) => d.history),
      };
    }),
  ),
);
