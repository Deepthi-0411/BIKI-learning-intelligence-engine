import { createContext, useContext, useMemo, type ComponentProps, type MouseEvent } from "react";
import ReactMarkdown, { type Components, type Options } from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";
import { stripMarkers } from "@/lib/citations";

/**
 * Replies stored before the backend fix (D36) can hold LaTeX whose backslash JSON turned into a control
 * character ("\text" -> TAB + "ext", "\frac" -> form feed + "rac", "\beta" -> backspace + "eta",
 * "\rho" -> CR + "ho"). Put the backslash back for the commands we see in physics answers.
 */
const BACKSPACE = String.fromCharCode(8); // built from its code: a literal \x08 trips no-control-regex
const BROKEN_LATEX: [RegExp, string][] = [
  [/\t(?=ext\{|imes|heta|au\b|riangle)/g, "\\t"],
  [/\f(?=rac)/g, "\\f"],
  [new RegExp(`${BACKSPACE}(?=eta|ar\\{|ig)`, "g"), "\\b"],
  [/\r(?=ho\b|ight)/g, "\\r"],
];

/** The model writes LaTeX as \( … \) and \[ … \]; remark-math reads $ … $ and $$ … $$. */
function normaliseMath(text: string): string {
  for (const [broken, fixed] of BROKEN_LATEX) text = text.replace(broken, fixed);
  return text
    .replace(/\\\[([\s\S]+?)\\\]/g, (_, m: string) => `\n$$\n${m.trim()}\n$$\n`)
    .replace(/\\\(([\s\S]+?)\\\)/g, (_, m: string) => `$${m.trim()}$`);
}

/** Inline evidence markers ("[E2]", "[E1, E3]", as kept by the backend's citation check) → links. */
const MARKER = /\[(E\d{1,2}(?:\s*,\s*E\d{1,2})*)\](?!\()/g;
const CITE_PREFIX = "#cite-";

function linkMarkers(text: string): string {
  return text.replace(MARKER, (_, ids: string) =>
    ids
      .split(",")
      .map((id) => `[${id.trim()}](${CITE_PREFIX}${id.trim()})`)
      .join(""),
  );
}

export interface AnswerMarkdownProps {
  text: string;
  /** Element-id prefix of this message's reference list items (`${anchorPrefix}-E1`). */
  anchorPrefix?: string;
  /** Evidence ids that have a resolved citation; other markers are shown without a link. */
  citedIds?: ReadonlySet<string>;
  /** Hide the inline evidence markers (the chat bubble); the diagnostics panel keeps them. */
  hideMarkers?: boolean;
  className?: string;
}

interface CiteTarget {
  anchorPrefix?: string;
  citedIds?: ReadonlySet<string>;
}

const CiteContext = createContext<CiteTarget>({});

/** Scroll to and briefly highlight this message's reference-list entry. */
function jump(e: MouseEvent<HTMLAnchorElement>, targetId: string) {
  const el = document.getElementById(targetId);
  if (!el) return;
  e.preventDefault();
  el.scrollIntoView({ behavior: "smooth", block: "nearest" });
  el.classList.add("cite-flash");
  window.setTimeout(() => el.classList.remove("cite-flash"), 1200);
}

/** `[E2](#cite-E2)` → a chip linking to the reference; any other link opens in a new tab. */
function AnswerLink({ href, children }: ComponentProps<"a">) {
  const { anchorPrefix, citedIds } = useContext(CiteContext);
  if (href?.startsWith(CITE_PREFIX)) {
    const id = href.slice(CITE_PREFIX.length);
    const targetId = anchorPrefix ? `${anchorPrefix}-${id}` : null;
    if (!targetId || (citedIds && !citedIds.has(id))) {
      return <span className="cite-chip cite-chip-plain">{id}</span>;
    }
    return (
      <a
        href={`#${targetId}`}
        className="cite-chip"
        aria-label={`Source ${id}`}
        onClick={(e) => jump(e, targetId)}
      >
        {id}
      </a>
    );
  }
  return (
    <a href={href} target="_blank" rel="noopener noreferrer">
      {children}
    </a>
  );
}

const COMPONENTS: Components = { a: AnswerLink };
const REMARK: Options["remarkPlugins"] = [remarkGfm, [remarkMath, { singleDollarTextMath: true }]];
const REHYPE: Options["rehypePlugins"] = [[rehypeKatex, { throwOnError: false, strict: "ignore" }]];

export default function AnswerMarkdown({
  text,
  anchorPrefix,
  citedIds,
  hideMarkers,
  className,
}: AnswerMarkdownProps) {
  const cite = useMemo(() => ({ anchorPrefix, citedIds }), [anchorPrefix, citedIds]);
  return (
    <CiteContext.Provider value={cite}>
      <div className={className ?? "prose-answer break-words text-[15px] leading-relaxed text-ink"}>
        <ReactMarkdown remarkPlugins={REMARK} rehypePlugins={REHYPE} components={COMPONENTS}>
          {hideMarkers ? stripMarkers(normaliseMath(text)) : linkMarkers(normaliseMath(text))}
        </ReactMarkdown>
      </div>
    </CiteContext.Provider>
  );
}
