import { PhotoChecker } from "./components/PhotoChecker";

export default function Home() {
  return (
    <main className="mx-auto max-w-6xl px-5 py-10 md:px-10 md:py-16">
      <header className="flex items-baseline justify-between gap-6 border-b border-mist pb-5">
        <p className="font-display text-lg font-bold tracking-tight">WolfCheck</p>
        <a
          href="https://github.com/devnn-co/wolfdog-trait-checker"
          className="text-sm text-stone underline decoration-mist underline-offset-4 hover:text-ink"
        >
          How it was built
        </a>
      </header>

      <div className="mt-12 max-w-2xl">
        <h1 className="font-display text-[clamp(2.5rem,6vw,4.25rem)] leading-[1.02] font-bold tracking-tight">
          Does this dog look like a wolf?
        </h1>
        <p className="mt-5 text-lg text-stone">
          Upload a photo and a trained model compares the animal&apos;s appearance with wolves, northern breeds like
          huskies, and other dogs.
        </p>
      </div>

      <div className="mt-6">
        <PhotoChecker />
      </div>

      <aside className="mt-16 max-w-2xl border-t border-mist pt-6 text-stone">
        <h2 className="font-display text-lg font-semibold text-ink">What this can&apos;t tell you</h2>
        <p className="mt-2">
          The model only describes how an animal looks. It can&apos;t tell you a dog&apos;s ancestry or wolf content:
          plenty of wolfdogs look like ordinary dogs, and huskies, malamutes, Tamaskans and shepherd mixes often look
          like wolves. Only a DNA test or an experienced evaluator can answer that. Never use this to decide a
          dog&apos;s legal status, adoption or euthanasia.
        </p>
      </aside>
    </main>
  );
}
