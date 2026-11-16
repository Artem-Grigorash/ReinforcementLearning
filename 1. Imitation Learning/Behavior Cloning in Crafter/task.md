# Behavior Cloning in Crafter

Teach a neural network to play a small version of Crafter by copying an expert. Reuse the ResNet body, action sampling, and training loop from Go; build a head that turns the 9x9 view into one of seven actions.

The default 16-game, five-epoch run is for debugging. To watch the intended behavior—collecting wood, placing a table, making a pickaxe, and mining stone—use the full-run settings in `task.ipynb`: `DEMONSTRATION_GAMES = 100`, `EPOCHS = 30`, and `EVALUATION_GAMES = 100`. Compare the agent's cumulative-health reward across those test worlds as well.
