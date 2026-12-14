import test from "node:test";
import assert from "node:assert/strict";
import {choices} from "../lib/snaptrade-links";
test("stable account references do not reveal account identifiers",()=>{
  const data={id:"secret-uuid",masked_account_number:"12345678"};
  const [choice]=choices([data],"test");
  assert.match(choice.label,/5678/);
  assert.doesNotMatch(JSON.stringify(choice),/secret-uuid|12345678/);
  assert.equal(choices([data],"test")[0].key,choice.key);
  assert.notEqual(choices([{...data,id:"other"}],"test")[0].key,choice.key);
  assert.deepEqual(choices([{},null,{...data,kind:"loan"}],"test"),[]);
});
