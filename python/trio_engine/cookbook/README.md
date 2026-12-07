# The cookbook

One recipe for each model and card: `<model>/<card>.toml`, where `<model>` is
the catalog's row (`personaplex`, `minicpm-o`) and `<card>` is the card as
`trio_engine.recipe.card()` names it (`h200`, `h100-80gb-hbm3`).

A recipe is made by load-testing its model on that card (a `trio tune`
that does it is still to come; until then a recipe is written from a run of
`trio bench` there), and is served as it is by `trio serve`, which prints which recipe it
serves by. A recipe names every knob of every stepper of its model and reads
no other file: there is no shared base, nothing is inherited or merged. So
making or changing one recipe moves no other model and no other card.

A model with no recipe for its card is served by where a tune starts from
(`trio_engine.recipe.START_STEPPER`), and says that it is not tuned there.
