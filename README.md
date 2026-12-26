Hi! To run project, clone repo, extract data from 
./data/clean.tar.xz archive, then run rank.py.

made a car recommendation system that
receives certain user preferences and outputs a ranking
of static car data. 
    Obtain data containing several features, including:
        location (for calculating distance),
        price / TCO,
        equipment (num seats, gas/electric/hybrid),
        fuel efficiency,
        "reliability" (for used cars?),
        total mileage,
        techspec, availability, ...

    Decide on ranking strategies:
        tf-idf,
        cosine similarity,
        heuristic,
        weighted sum,
        score function/topsis,
        etc.
    Make model implementing strategies, and output
    results in a legible format.

used visor, nhtsa, fuelefficiency.gov
pretty uninspired tbh
Resources: recommendation systems (wikipedia), netflix 
problem.
