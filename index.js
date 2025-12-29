import path from 'path'
import { fileURLToPath } from 'url'
import readline from 'readline/promises'
import { pipeline, TextStreamer } from '@huggingface/transformers'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)
const localModelPath = path.join(__dirname, 'Qwen3-0.6B-ONNX')

// 初始化 readline 接口
const rl = readline.createInterface({
	input: process.stdin,
	output: process.stdout,
})

console.log('正在加载模型，请稍候...')

// 创建 text-generation pipeline
const generator = await pipeline('text-generation', localModelPath, {
	dtype: 'q4f16',
	device: 'cpu',
})

console.log('\n--- 聊天机器人已就绪 (输入 "exit" 退出) ---')

// 维护对话历史
const messages = [{ role: 'system', content: 'You are a helpful assistant.' }]

while (true) {
	const userInput = await rl.question('\nUser: ')

	if (
		userInput.toLowerCase() === 'exit' ||
		userInput.toLowerCase() === 'quit'
	) {
		console.log('再见！')
		break
	}

	if (!userInput.trim()) continue

	// 添加用户消息到历史
	messages.push({ role: 'user', content: userInput })

	process.stdout.write('\nAssistant: ')

	// 创建流式输出器
	const streamer = new TextStreamer(generator.tokenizer, {
		skip_prompt: true,
		skip_special_tokens: true,
		callback_function: (text) => {
			process.stdout.write(text)
		},
	})

	// 生成响应
	const output = await generator(messages, {
		max_new_tokens: 512,
		do_sample: false,
		streamer: streamer,
	})

	// 将助手的回答存入历史
	const assistantReply = output[0].generated_text.at(-1).content
	messages.push({ role: 'assistant', content: assistantReply })

	process.stdout.write('\n')
}

rl.close()
