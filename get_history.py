import json
h = json.load(open('models/training_history.json'))
print('Epoch | Train Loss | Val Loss | Train Acc | Val Acc | LR')
print('------|-----------|----------|-----------|---------|------')
for i in range(len(h['train_loss'])):
    print(f'{i+1:5d} | {h["train_loss"][i]:9.4f} | {h["val_loss"][i]:8.4f} | {h["train_acc"][i]:9.4f} | {h["val_acc"][i]:7.4f} | {h["lr"][i]:.2e}')
