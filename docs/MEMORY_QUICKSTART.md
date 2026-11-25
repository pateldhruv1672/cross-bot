# Standalone Cognitive Memory

This package provides a persistent, inspectable SQLite semantic/spatial/
visual/episodic memory with no required third-party Python dependencies.

## Example

```python
from cogport.memory import MemoryStore

mem = MemoryStore('memory.sqlite')
mem.put_entity('red_ball', 'red sphere', frame='world', xyz=[0.2,-0.08,0.82],
               attributes={'color':'red'}, origin='isaac_gt')
mem.add_visual_observation('frame1-red', 'red_ball', robot='xarm_left',
    sensor='camera', frame='world', xyz=[0.2,-0.08,0.82],
    caption='red ball seen on tabletop', image_path='frame1.png')
mem.attach_embedding('red_ball', 'your-encoder-revision', [0.8,0.6])
print(mem.retrieve('red ball'))
print(mem.vector_search('your-encoder-revision', [0.8,0.6]))
print('frozen hash:', mem.save_snapshot('memory_snapshot.json'))
mem.close()

frozen = MemoryStore('memory.sqlite', writable=False)
print(frozen.retrieve('red ball'))
frozen.close()
```

**Research note:** storing RGB/depth *paths* is not visual understanding by
itself. Visual captions and embeddings need to be produced by a real perception
pipeline with logged source and encoder version. A frozen benchmark should
read the same snapshot for every compared embodiment. Episodic logs produced
while evaluating must not alter the frozen memory.
