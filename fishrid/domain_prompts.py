"""Zero-shot domain classes and prompt ensembles for the CLIP tagger.

Kept separate from scripts/clip_domain_tag.py so the labelling page, tests
and notebook all agree on the class list. Edit prompts here only.
"""

DOMAINS = [
    "underwater",          # diver / snorkel / rock-pool shots, live fish
    "in_hand",             # held by an angler (hand, fingers, held by jaw)
    "on_surface",          # on rocks, concrete, pier, sand, grass, ground
    "boat_deck",           # on a boat deck, in a fish box on board
    "market_kitchen",      # ice, tray, plate, cutting board, foil, counter
    "aquarium",            # live fish behind glass, public aquarium
    "not_a_photo",         # drawing, plate, stamp, specimen jar, screenshot
]

# Out-of-water styles that look like FISHR users' photos -> oversampled.
ANGLER_STYLE = ("in_hand", "on_surface", "boat_deck", "market_kitchen")

PROMPTS = {
    "underwater": [
        "an underwater photo of a fish",
        "a photo of a fish swimming over a rocky reef",
        "a scuba diver's photo of a fish in the sea",
        "a snorkelling photo of a fish in blue water",
        "a fish among seaweed underwater",
        "a photo of a fish in a rock pool",
    ],
    "in_hand": [
        "a photo of a fish held in a person's hand",
        "an angler holding a freshly caught fish",
        "a fisherman holding up a fish by its jaw",
        "a hand gripping a dead fish",
        "a person holding a fish they caught from the shore",
        "a fish held in front of the sea by an angler",
    ],
    "on_surface": [
        "a dead fish lying on rocks",
        "a freshly caught fish lying on concrete",
        "a fish lying on the ground next to a fishing rod",
        "a caught fish on a pier",
        "a fish on wet stones by the sea",
        "a fish lying on sand on the beach",
        "a fish with a fishing lure in its mouth lying on the ground",
    ],
    "boat_deck": [
        "a fish on the deck of a fishing boat",
        "a caught fish in a fish box on a boat",
        "a fish on a boat floor next to fishing gear",
        "fishermen's catch on board a small boat",
    ],
    "market_kitchen": [
        "a fish for sale on ice at a fish market",
        "a whole fish on a kitchen cutting board",
        "a raw fish on a plate",
        "a fish in a foil tray in a kitchen",
        "fish displayed at a fishmonger's counter",
        "a gutted fish ready for cooking",
    ],
    "aquarium": [
        "a fish in an aquarium tank",
        "a photo of a fish taken through aquarium glass",
        "a fish at a public aquarium",
    ],
    "not_a_photo": [
        "a scientific drawing of a fish",
        "an old engraving of a fish",
        "a fish illustration from a book",
        "a postage stamp showing a fish",
        "a preserved fish specimen in a jar",
        "a screenshot of a phone app",
        "an x-ray image of a fish",
    ],
}

assert list(PROMPTS) == DOMAINS
