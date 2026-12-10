Запуск:

Терминал 1 - 
ollama serve

Терминал 2 - 
ollama pull qwen2.5:3b-instruct
export LLM_MODEL=qwen2.5:3b-instruct

.venv/bin/python retrieve.py --docs data/documents.jsonl --questions data/questions_train.jsonl --out outputs/train
.venv/bin/python generate.py --mode both --out outputs/train
.venv/bin/python evaluate.py all --out outputs/train

.venv/bin/python retrieve.py --docs data/documents.jsonl --questions data/questions_test.jsonl --out outputs/test
.venv/bin/python generate.py --mode both --out outputs/test
.venv/bin/python evaluate.py all --out outputs/test
