"""Step 1: look at the data before modelling anything.   Run: py explore_data.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load_banking77


def main(loader=load_banking77):
    train, test, names = loader()
    print(f"Train rows : {len(train)}")
    print(f"Test rows  : {len(test)}")
    print(f"Intents    : {len(names)}")

    counts = train["label"].value_counts()
    print(f"\nExamples per intent (train): min {counts.min()}, median {int(counts.median())}, max {counts.max()}")
    print("Smallest classes:", [(names[i], int(n)) for i, n in counts.nsmallest(3).items()])
    print("Largest classes :", [(names[i], int(n)) for i, n in counts.nlargest(3).items()])

    words = train["text"].str.split().str.len()
    print(f"\nWords per query: mean {words.mean():.1f}, median {int(words.median())}, max {int(words.max())}")

    print("\n5 random examples:")
    for _, r in train.sample(5, random_state=0).iterrows():
        print(f"  [{names[r['label']]}] {r['text']}")

    Path("results").mkdir(exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.bar(range(len(counts)), counts.sort_index().values)
    plt.title("Training examples per intent")
    plt.xlabel("intent id")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig("results/class_distribution.png", dpi=120)
    print("\nSaved results/class_distribution.png")


if __name__ == "__main__":
    main()
