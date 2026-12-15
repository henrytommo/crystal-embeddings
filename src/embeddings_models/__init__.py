"""Embed crystals (as crystal-dsl strings) and predict their properties.

    dataset.py   JARVIS dft_3d -> frozen CSV of DSL strings, properties, split
    features.py  DSL strings -> padded numpy arrays (v1: no coordinates)
    model.py     SiteSetModel: sites -> weighted mean -> z -> band gap
    train.py     train one config, evaluate, save the run
"""
