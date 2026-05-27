import json 
f = open('DATA_EXPLORATION_AND_DEFENSES.ipynb', 'r', encoding='utf-8') 
nb = json.load(f) 
f.close() 
nb['metadata'].pop('widgets', None) 
f = open('DATA_EXPLORATION_AND_DEFENSES.ipynb', 'w', encoding='utf-8') 
json.dump(nb, f, indent=1) 
f.close() 
print('Fixed successfully!') 
