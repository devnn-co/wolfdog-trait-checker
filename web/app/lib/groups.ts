import type { ClassName } from "./api";

// How each group is named and coloured on the page. Keep in sync with
// READABLE_NAMES in src/wolfcheck/predict.py.
export const GROUPS: Record<ClassName, { name: string; verdict: string; colour: string; blurb: string }> = {
  wolf: {
    name: "Wolf",
    verdict: "a wolf",
    colour: "bg-wolf",
    blurb: "Grey wolves, wild and captive.",
  },
  northern_breed: {
    name: "Northern breed",
    verdict: "a northern breed",
    colour: "bg-northern",
    blurb: "Huskies, malamutes and other wolf-like spitz breeds.",
  },
  other_dog: {
    name: "Other dog",
    verdict: "another kind of dog",
    colour: "bg-otherdog",
    blurb: "Every other kind of dog, including shepherds and wolfhounds.",
  },
};

export const GROUP_ORDER: ClassName[] = ["wolf", "northern_breed", "other_dog"];
