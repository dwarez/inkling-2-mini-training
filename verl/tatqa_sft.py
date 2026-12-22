"""Render TAT-QA exactly as prompt/completion, keeping prompt tokens outside the loss."""
from datasets import load_dataset
import torch


class TATQASFTDataset(torch.utils.data.Dataset):
    def __init__(self, parquet_files, tokenizer, config, processor=None, max_samples=-1):
        data = load_dataset('parquet', data_files=parquet_files, split='train')
        self.data = data if max_samples < 0 else data.select(range(min(max_samples, len(data))))
        self.processor = processor or tokenizer
        self.max_length = config.max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data[index]
        kwargs = dict(tokenize=True, return_dict=True, return_tensors='pt', **row['chat_template_kwargs'])
        prompt = self.processor.apply_chat_template(row['prompt'], add_generation_prompt=True, **kwargs)['input_ids'][0]
        full = self.processor.apply_chat_template(row['prompt'] + row['completion'], **kwargs)['input_ids'][0]
        if len(full) > self.max_length or len(prompt) >= len(full) or not torch.equal(full[:len(prompt)], prompt):
            raise ValueError(f'Invalid prompt/completion token boundary or length for TAT-QA {row["uid"]}')
        loss_mask = torch.ones_like(full)
        loss_mask[:len(prompt)] = 0
        return {'input_ids': full, 'position_ids': torch.arange(len(full)), 'loss_mask': loss_mask}
