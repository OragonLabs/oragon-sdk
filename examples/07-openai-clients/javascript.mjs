// Use Oragon from the official OpenAI JavaScript library.
//
//   npm install openai
//   oragon serve qwen2.5-1.5b          # in another terminal
//   node examples/07-openai-clients/javascript.mjs

import OpenAI from "openai";

// On this machine no token is needed and any key works. For a server started
// with --expose or --auth-token, set ORAGON_AUTH_TOKEN to that token.
const client = new OpenAI({
  baseURL: process.env.ORAGON_URL ?? "http://127.0.0.1:8080/v1",
  apiKey: process.env.ORAGON_AUTH_TOKEN ?? "local",
});

const reply = await client.chat.completions.create({
  model: "qwen2.5-1.5b",
  messages: [{
    role: "user",
    content: "Rewrite this so it sounds friendly, in one sentence: " +
      "'Your request is denied. Submit the form again with the correct date.'",
  }],
});
console.log(reply.choices[0].message.content);
