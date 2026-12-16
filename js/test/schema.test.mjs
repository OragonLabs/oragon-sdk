import assert from "node:assert/strict";
import { test } from "node:test";

import { checkSchema } from "../dist/index.js";

test("types, required keys, nested objects, items and enum", () => {
  const schema = {
    type: "object",
    required: ["id", "lines"],
    properties: {
      id: { type: "integer" },
      paid: { type: "boolean" },
      note: { type: ["string", "null"] },
      status: { enum: ["open", "closed"] },
      owner: { type: "object", required: ["name"], properties: { name: { type: "string" } } },
      lines: { type: "array", items: { type: "object", required: ["amount"], properties: { amount: { type: "number" } } } },
    },
  };
  assert.deepEqual(checkSchema(schema, { id: 1, lines: [{ amount: 2.5 }], note: null, status: "open", owner: { name: "A" } }), []);
  assert.deepEqual(
    checkSchema(schema, { id: 1.5, paid: "yes", note: 3, status: "lost", owner: {}, lines: [{ amount: "2" }, {}] }),
    [
      "id is not of type 'integer'",
      "paid is not of type 'boolean'",
      "note is not of type 'string' or 'null'",
      'status is not one of ["open","closed"]',
      "missing required key owner.name",
      "lines[0].amount is not of type 'number'",
      "missing required key lines[1].amount",
    ],
  );
  assert.deepEqual(checkSchema(schema, []), ["top level is not an object"]);
  assert.deepEqual(checkSchema({ type: "array", items: { type: "string" } }, ["a", 1]), ["[1] is not of type 'string'"]);
  assert.deepEqual(checkSchema({}, 42), [], "an empty schema accepts anything");
});
