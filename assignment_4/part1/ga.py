"""Two-gene GA shared by the training search and deterministic controls."""

from dataclasses import asdict, dataclass
from math import fsum, isfinite
from random import Random
from statistics import mean

from .errors import NonFiniteFit

ACTIVATIONS = ("relu", "sigmoid", "tanh")
MIN_BATCH, MAX_BATCH = 16, 1024
Chromosome = tuple[int, str]


@dataclass(frozen=True)
class Individual:
    id: int
    batch_size: int
    activation: str
    fitness: float
    birth: int
    parents: tuple[int, int] | None = None

    @property
    def genes(self):
        return self.batch_size, self.activation

    def record(self, generation):
        return {**asdict(self), "age": generation - self.birth}


def validate(genes):
    batch, activation = genes
    if type(batch) is not int or not MIN_BATCH <= batch <= MAX_BATCH or activation not in ACTIVATIONS:
        raise ValueError(f"Illegal chromosome {genes!r}")


def roulette_probabilities(scores):
    if not scores or any(not isfinite(score) or score < 0 for score in scores):
        raise ValueError("Roulette requires a nonempty vector of finite nonnegative scores")
    total = fsum(scores)
    if total == 0:
        return [1 / len(scores)] * len(scores)
    return [score / total for score in scores]


def draw_parents(rng, population, pairs):
    probabilities = roulette_probabilities([item.fitness for item in population])
    draws = rng.choices(population, weights=probabilities, k=2 * pairs)
    return list(zip(draws[::2], draws[1::2]))


def crossover(left, right):
    return (left[0], right[1]), (right[0], left[1])


def random_reset(genes, rng, batch_probability, activation_probability):
    batch, activation = genes
    if rng.random() < batch_probability:
        batch = rng.randint(MIN_BATCH, MAX_BATCH)
    if rng.random() < activation_probability:
        activation = rng.choice(ACTIVATIONS)
    return batch, activation


def replace_oldest(population, children):
    if len(children) > len(population):
        raise ValueError("Replacement batch exceeds population size")
    oldest = sorted(population, key=lambda item: (item.birth, item.id))[:len(children)]
    evicted = {item.id for item in oldest}
    survivors = [item for item in population if item.id not in evicted]
    return survivors + children, [item.id for item in oldest]


def winner(population):
    return min(population, key=lambda item: (-item.fitness, item.id))


def random_population(rng, size, activations=ACTIVATIONS):
    return [(rng.randint(MIN_BATCH, MAX_BATCH), rng.choice(activations)) for _ in range(size)]


def search(evaluate, *, seed, population_size, offspring, generations,
           batch_mutation, activation_mutation, initial=None, on_generation=None):
    if population_size < 2 or not 2 <= offspring <= population_size or offspring % 2 or generations < 0:
        raise ValueError("Require a positive population and an even offspring count within it")
    if not (0 <= batch_mutation <= 1 and 0 <= activation_mutation <= 1):
        raise ValueError("Mutation probabilities must be in [0, 1]")
    rng = Random(seed)
    if initial is None:
        initial = random_population(rng, population_size)
    if len(initial) != population_size:
        raise ValueError("Initial population has the wrong size")
    cache = {}
    born = []
    history = []

    def create(genes, generation, parents=None):
        validate(genes)
        if genes not in cache:
            score = float(evaluate(genes))
            if not isfinite(score):
                raise NonFiniteFit("objective_score")
            if score < 0:
                raise ValueError(f"Invalid fitness for {genes}: {score}")
            cache[genes] = score
        item = Individual(len(born), *genes, cache[genes], generation, parents)
        born.append(item)
        return item

    population = [create(genes, 0) for genes in initial]
    historical = winner(population)
    evictions = []
    for generation in range(generations + 1):
        if generation:
            children = []
            for left, right in draw_parents(rng, population, offspring // 2):
                for genes in crossover(left.genes, right.genes):
                    mutated = random_reset(genes, rng, batch_mutation, activation_mutation)
                    children.append(create(mutated, generation, (left.id, right.id)))
            population, evictions = replace_oldest(population, children)
        best = winner(population)
        historical = winner([historical, best])
        row = {
            "generation": generation,
            "mean_fitness": mean(item.fitness for item in population),
            "max_fitness": best.fitness,
            "winner_id": best.id,
            "historical_best_id": historical.id,
            "evicted_ids": evictions,
            "unique_evaluated": len(cache),
            "population": [item.record(generation) for item in population],
        }
        history.append(row)
        if on_generation is not None:
            on_generation(row)
    return {
        "history": history,
        "final_winner": best.record(generations),
        "historical_best": historical.record(generations),
        "individuals": [asdict(item) for item in born],
    }
