// Compiled with `tsc --noEmit` by `npm test`: the public types say what each call returns.
import {
  Decision,
  Oragon,
  connectVoice,
  user,
  type ChatCompletion,
  type VoiceCall,
  type VoiceEvent,
} from "../dist/index.js";

async function check(client: Oragon): Promise<void> {
  const reply: ChatCompletion = await client.chat.generate({ messages: [user("hi")] });
  const content: string | null = reply.choices[0]!.message.content;
  const decision: Decision = await client.chat.generate({
    messages: [user("hi")],
    responseFormat: { type: "choice", choices: ["yes", "no"] },
  });
  const label: string | null = decision.choice;
  const data = await client.chat.generate<{ name: string }>({
    messages: [user("hi")],
    responseSchema: { type: "object", properties: { name: { type: "string" } } },
  });
  const name: string = data.name;
  for await (const item of client.chat.generate({ messages: [user("hi")], stream: true })) {
    if (typeof item === "string") void item.length;
    else void item.choices[0]!.message.content;
  }
  const vectors: number[][] = await client.embeddings.create("text");
  const caps = await client.capabilities();
  const lacks: string[] = caps.lacks();
  void [content, label, name, vectors, lacks];
}
void check;

async function voice(): Promise<void> {
  const call: VoiceCall = await connectVoice({
    url: "https://voice.example.com",
    token: "oct1.token",
    settings: { turn: "smart", interruptions: "on" },
    on: { turn_end: (event: VoiceEvent) => void event.text },
    tools: { weather: async (args: { city: string }) => ({ city: args.city }) },
  });
  const voiceName: string = call.voice;
  call.say("One moment.");
  call.close();
  void voiceName;
}
void voice;
