# Project Proposal

## Title

Saying It Right: Disambiguating Chinese Polyphonic Characters with RAG-Based In-Context Learning vs. Just-In-Time Reinforcement Learning

## Description

AI-generated voiceovers often mispronounce Chinese polyphonic characters — characters like 行 (xíng / háng) or 长 (cháng / zhǎng) whose pronunciation depends on context — so I will study how well LLMs predict the correct pinyin for a marked polyphonic character in a sentence, using the CPP dataset (99,264 labeled sentences) and measuring accuracy both overall and on a subset of genuinely ambiguous characters. I will compare two approaches that keep the model's weights frozen: in-context learning with retrieval-augmented generation (RAG), where the prompt includes dictionary entries for each possible reading of the character, and Just-In-Time Reinforcement Learning (JitRL), which adjusts the model's output probabilities at test time based on how similar training examples were answered. Because JitRL is a training-free alternative to conventional finetuning, I would welcome faculty feedback on using it for the finetuning component; if parameter-efficient finetuning (e.g., LoRA) is preferred, I will use that instead.
