import { useEffect, useId, useState, type CSSProperties, type ReactNode } from "react";
import { useMediaQuery } from "@/hooks/use-media-query";
import { readLocalStorage, writeLocalStorage } from "@/lib/storage";
import "./AboutBamboo.css";

const seenKey = "pandects.about.bamboo";
const desktop = "(min-width: 1024px) and (hover: hover) and (pointer: fine)";

export function AboutBamboo() {
  const isDesktop = useMediaQuery(desktop);
  const [show, setShow] = useState(false);

  useEffect(() => {
    if (!isDesktop || readLocalStorage(seenKey)) return;

    let cancelled = false;
    const reveal = () => {
      if (cancelled || readLocalStorage(seenKey)) return;
      writeLocalStorage(seenKey, "1");
      // Skip the egg if the browser cannot remember it.
      if (readLocalStorage(seenKey) === "1") setShow(true);
    };

    const frame = requestAnimationFrame(() => {
      // Two newly opened About tabs can reach the first paint together.
      if (navigator.locks) {
        void navigator.locks.request(seenKey, reveal).catch(reveal);
      } else {
        reveal();
      }
    });
    return () => {
      cancelled = true;
      cancelAnimationFrame(frame);
    };
  }, [isDesktop]);

  // A temporary resize must neither discard the first visit nor restart it.
  return show ? <Bamboo visible={isDesktop} /> : null;
}

type Stroke = {
  d: string;
  width: number;
  start: number;
  duration: number;
  reverse?: boolean;
};

function Line({ d, width, start, duration, reverse }: Stroke) {
  const style = {
    "--start": `${start}ms`,
    "--duration": `${duration}ms`,
    "--offset": reverse ? -1 : 1,
  } as CSSProperties;
  return (
    <path className="trace" d={d} pathLength="1" fill="none"
      strokeWidth={width} style={style} />
  );
}

// Only soften the moving edge of the wet brush. The actual ink and dry
// bristle marks inside the mask stay sharp at any display density.
function Ink({ children, brush, tip, ...stroke }: Stroke & {
  children: ReactNode;
  brush?: "cane" | "leaf";
  tip?: Stroke;
}) {
  const mask = useId();
  return (
    <>
      <mask id={mask} stroke="white" strokeLinecap="round">
        {tip && <g opacity=".63"><Line {...tip} /></g>}
        <g filter={brush && `url(#bamboo-${brush}-wash)`}>
          <Line {...stroke} />
        </g>
      </mask>
      <g mask={`url(#${mask})`}>{children}</g>
    </>
  );
}

type Point = [number, number];

// Each brush mark has a 100-unit axis from its base to its tip.
// Negative widths flip the curve of a leaf.
function brush([x, y]: Point, [u, v]: Point, width: number) {
  const angle = Math.atan2(v - y, u - x) * 180 / Math.PI;
  return `translate(${x} ${y}) rotate(${angle}) scale(${Math.hypot(u - x, v - y) / 100} ${width / 20})`;
}

const blades = {
  arch: {
    edge: "M0 0Q12-9 21-13Q34-20 53-18L58-17.2 56-18Q79-13 100 0",
    back: "Q82-5 69-4L74-5 51-2 48-2.3Q26 1 12-1Z",
    vein: "M6-2Q33-14 50-12L38-10Q53-13 82-6Q47-12 27-6Z",
  },
  narrow: {
    edge: "M0 0Q26-10 44-10.2L42-10.7Q56-11 68-8L100 0",
    back: "Q75-2 58 2C36 7 17-2 0 0",
    vein: "M9-1Q51-9 77-5L48-5 54-4Z",
  },
  curl: {
    edge: "M0 0C14-3 18-16 45-16Q61-16 76-9L73-11 87-4 100 0",
    back: "C76-3 62 2 52 3Q24 4 15-1Z",
    vein: "M6-1Q46-12 82-4L56-6 59-5Q31-6 6-1",
  },
};

type LeafProps = Omit<Stroke, "d"> & {
  from: Point;
  to: Point;
  shape?: keyof typeof blades;
  tone?: number;
};

function Leaf({ from, to, width, start, duration, shape = "arch", tone = 1, reverse }: LeafProps) {
  const { edge, back, vein } = blades[shape];
  const sweep = shape === "narrow"
    ? "M-14 2Q42-10 114 1"
    : "M-14 4Q34-20 69-8L114 3";
  return (
    <g transform={brush(from, to, width)} opacity={tone}>
      <g className="outward">
        <Line d={edge} start={start} duration={duration * (reverse ? .84 : 1)} width={.88} />
      </g>
      <g className={reverse ? "inward" : "outward"}>
        <Ink d={sweep} width={32} brush="leaf"
          start={start + duration * (reverse ? .6 : .24)} duration={duration * (reverse ? 1.24 : 1.46)} reverse={reverse}>
          <path fill="var(--leaf)" d={edge + back} />
          <path opacity=".36" d="M3 0Q19-5 27-7L16-3Q41-11 72-6Q44-9 29-5L41-6Z" />
          <path className="paper" opacity=".43" d={vein} />
          <path opacity=".64" d="M32-1L72-4Q59-.4 32-1M55-10Q77-8 100 0L87-4Z" />
          <path opacity=".28" d="M5-1Q14-6 29-8L25-7 40-9 57-7 35-6 16-2ZM73-6L101 .7 97 .4Z" />
          <path className="paper" opacity=".5" d="M23-2L61-5 45-3ZM39-1L57-2 52-1Z" />
        </Ink>
      </g>
    </g>
  );
}

function LowerCane() {
  return (
    <>
      <Line d="M8 618Q15 568 19 533L24 488Q25 481 26 475C31 439 35 405 39 353"
        width={1.35} start={110} duration={2550} />
      <Ink d="M18 637Q29 549 36 482T51 350" width={41} start={320} duration={2760} brush="cane"
        tip={{ d: "M14 627Q23 548 32 490C34 453 43 404 44 350", width: 10, start: 180, duration: 2660 }}>
        <path fill="url(#bamboo-cane)" d="M8 620C14 574 22 527 23 487Q32 484 48 488Q39 544 33 620Z" />
        <path fill="url(#bamboo-cane)" d="M24 480Q32 431 36 390L39 353Q49 356 61 354C54 394 49 445 47 482Q34 480 24 480" />
        <path opacity=".78" d="M9 613L17 563 15 568Q23 514 22 488L29 487 25 509 26 495 20 547 20 536 13 600Z" />
        <path opacity=".52" d="M24 480L29 453 29 457 38 354 45 356 41 376 42 357 36 410 36 397 29 468 31 448 29 480Z" />
        <path opacity=".38" d="M10 614Q20 541 33 490L21 557 25 547 16 611ZM25 479L35 430 33 459 42 379 47 354 38 439 38 429 33 476Z" />
        <path opacity=".54" d="M32 616Q37 559 48 486L44 495 40 520 43 507 36 564ZM46 481Q48 446 54 398L49 461 56 385 60 354 61 355Z" />
        <path className="paper" opacity=".6" d="M21 613L28 548 29 552 39 496 36 518 38 512 26 578 31 546ZM29 601L37 544 34 571ZM34 473L43 401 40 436 46 391 37 462 38 446Z" />
        <path className="paper" opacity=".48" d="M29 512L33 488 32 505ZM41 475L47 410 46 432 55 364 47 443 47 434ZM35 455L37 423 43 387Z" />
        <path opacity=".65" d="M22 491L34 489 27 494 33 492 25 499ZM37 357L48 355 42 359 40 364ZM32 512l1-6 .4 3ZM43 476l2-6-.5 7ZM29 469l2-4 .5 3Z" />
      </Ink>

      <Ink d="M10 477Q36 487 63 478" width={26} start={1370} duration={660}>
        <path d="M21 482Q25 478 29 480C35 482 46 483 50 480L48 484Q43 487 29 483L23 485Z" />
        <path d="M26 481L16 471 21 473 26 479 29 477 28 481M44 484Q49 474 60 468L54 474 52 480 50 479 47 485M24 484L20 490 22 484Z" />
        <path opacity=".67" d="M23 486Q35 484 47 488L43 489 34 487 32 488Z" />
      </Ink>
      <Line d="M46 483Q52 473 54 465" width={1.05} start={1660} duration={420} />
      <Ink d="M22 347Q49 355 74 348" width={21} start={2630} duration={605}>
        <path d="M36 352Q37 346 41 347Q55 352 63 347L61 352Q55 354 48 352L43 351Z" />
        <path d="M37 350L34 342 39 347 44 346 40 350M60 350L65 345 60 355 56 359 58 353M40 353L35 358 38 354Z" />
        <path opacity=".55" d="M37 354Q48 356 59 353L55 356 52 355 45 357Z" />
      </Ink>
    </>
  );
}

function LowerBranch() {
  return (
    <>
      <Ink d="M51 353Q78 342 91 321Q96 306 98 291" width={14} start={2890} duration={840}>
        <path d="M56 350Q77 341 87 330L92 318 93 313 95 312 98 290 96 315 89 332Q74 347 55 353Z" />
        <path d="M67 346L74 329 72 339 83 327 76 338 69 346ZM80 337l7-1-4 2Z" />
      </Ink>
      <Leaf from={[98, 294]} to={[90, 231]} width={14} start={3480} duration={690} shape="narrow" tone={.78} />
      <Line d="M87 331Q96 315 104 310L114 304" width={1.15} start={3770} duration={510} />
      <Leaf from={[103, 311]} to={[140, 239]} width={-15} start={4110} duration={775} reverse />
      <Ink d="M83 334Q111 296 155 288L183 291" width={18} start={4790} duration={865}>
        <path d="M85 331Q96 316 103 309L113 304Q140 282 181 292L160 290 155 291Q132 291 115 306L110 307Q102 312 89 332Z" />
        <path d="M131 295Q142 284 160 282L148 286 138 293ZM158 289Q176 279 187 284Q173 282 158 290Z" />
      </Ink>
      <Leaf from={[131, 294]} to={[206, 248]} width={17} start={5220} duration={760} />
      <Leaf from={[160, 289]} to={[234, 310]} width={17} start={5910} duration={630} shape="narrow" tone={.83} reverse />
      <Leaf from={[159, 289]} to={[217, 373]} width={21} start={6490} duration={930} />
      <Leaf from={[128, 296]} to={[151, 393]} width={-17} start={7340} duration={795} shape="curl" reverse />
    </>
  );
}

function MiddleCane() {
  return (
    <>
      <Line d="M40 350Q43 307 47 286L51 234" width={1.2} start={8160} duration={1070} />
      <Ink d="M49 370Q56 289 61 229" width={35} start={8480} duration={1330} brush="cane"
        tip={{ d: "M43 356Q50 296 54 233", width: 7, start: 8250, duration: 1140 }}>
        <path fill="url(#bamboo-cane)" d="M39 348Q47 294 51 235Q58 237 69 235L64 290 64 296Q61 314 60 348Q55 351 39 348" />
        <path opacity=".69" d="M39 348Q43 330 50 235L55 236 52 246 52 241 48 290 47 282 45 325 44 319 43 347ZM60 348L68 235 69 239 64 311Z" />
        <path opacity=".42" d="M50 349L52 320 48 336 55 237 58 245 53 284 54 262ZM59 346L60 320 68 239 63 320 63 304Z" />
        <path className="paper" opacity=".55" d="M53 348L55 309 54 313 62 239 61 268 58 286 59 275ZM47 334L51 287 51 300Z" />
        <path opacity=".5" d="M39 347L41 337 43 342 44 339 43 346ZM50 238L61 237 54 241 56 240 52 245Z" />
      </Ink>
      <Line d="M69 235Q63 281 64 290L62 310" width={.92} start={9610} duration={840} />
      <Ink d="M78 229Q53 236 41 227" width={18} start={9200} duration={475}>
        <path d="M47 233L53 230Q60 233 68 231L75 227 69 234Q63 235 54 233ZM65 233L69 226 68 231 77 224 72 231ZM52 233L47 226 54 231Z" />
        <path opacity=".64" d="M49 236L54 234 63 236 69 234 65 237 55 236Z" />
      </Ink>

      <Ink d="M65 238Q45 225 33 192L23 167" width={23} start={9460} duration={820}>
        <path d="M57 234L41 214 31 190 13 173 32 187 38 199 44 214 57 225Z" />
        <path d="M48 223L37 219 44 220 51 224ZM31 189L27 166 31 158 29 168 34 193Z" />
      </Ink>
      <Leaf from={[29, 172]} to={[44, 103]} width={-15} start={10020} duration={740} shape="curl" />
      <Leaf from={[19, 179]} to={[-19, 121]} width={-17} start={10600} duration={645} tone={.73} reverse />
      <Line d="M39 211Q20 198 4 201" start={10880} duration={635} width={1.18} />
      <Leaf from={[23, 201]} to={[-10, 265]} width={-18} start={11300} duration={650} />
      <Leaf from={[40, 211]} to={[19, 288]} width={12} shape="narrow" start={11850} duration={720} tone={.66} reverse />
    </>
  );
}

function Crown() {
  return (
    <>
      <Line d="M52 232Q58 157 57 142L60 108 61 77" width={1.08} start={12520} duration={1540} />
      <Ink d="M59 252Q64 166 66 74" width={31} start={12750} duration={1790} brush="cane"
        tip={{ d: "M54 232Q57 173 60 142L63 79", width: 6, start: 12620, duration: 1570 }}>
        <path fill="url(#bamboo-cane)" d="M51 231Q56 176 57 144Q62 146 71 143L68 183 68 193 67 230Q60 233 51 231M57 140L61 78Q65 80 72 77L70 106 70 139Q65 142 57 140" />
        <path opacity=".72" d="M51 230L57 144 60 145 57 185 57 171 55 215 56 205 54 230ZM57 139L61 80 64 78 60 111 61 105 60 140ZM65 229L71 144 69 203 69 191 67 230Z" />
        <path opacity=".44" d="M54 231L60 163 61 177 61 155 58 216 62 183 57 230ZM67 140L72 77 69 140Z" />
        <path className="paper" opacity=".57" d="M59 225L64 167 63 192 60 218ZM62 139L64 106 67 83 66 107 65 97Z" />
      </Ink>
      <Ink d="M50 138Q63 146 79 138" width={18} start={13320} duration={460}>
        <path d="M54 144L56 140Q64 141 72 138L69 143 62 144ZM58 142L50 136 56 138 60 143M68 142L73 134 72 141Z" />
      </Ink>
      <Line d="M71 78Q68 107 70 139" width={.86} start={14110} duration={590} />
      <Ink d="M65 145Q93 125 116 104" width={16} start={14410} duration={715}>
        <path d="M66 142L82 132 99 115 115 106 110 111 100 117 84 134 70 144Z" />
      </Ink>
      <Line d="M84 132L91 123Q93 115 94 103" width={1.25} start={14770} duration={470} />
      <Leaf from={[95, 107]} to={[87, 63]} width={11} start={15140} duration={560} shape="narrow" />
      <Leaf from={[111, 109]} to={[142, 49]} width={-13} start={15620} duration={690} tone={.72} reverse />
      <Line d="M98 117Q110 120 115 126" width={1.2} start={16100} duration={360} />
      <Leaf from={[111, 123]} to={[144, 192]} width={17} start={16350} duration={765} />
      <Leaf from={[98, 118]} to={[93, 183]} width={-12} start={17030} duration={660} shape="curl" reverse />

      <Ink d="M81 73Q66 80 54 73" width={13} start={17650} duration={465}>
        <path d="M58 77Q63 73 73 75L71 77 65 78ZM62 76L56 71 61 73 65 77M69 76L75 71 72 76Z" />
      </Ink>
      <Line d="M65 76Q61 49 47 34" width={1.55} start={17930} duration={610} />
      <g className="shoot">
        <Leaf from={[56, 47]} to={[3, 46]} width={-12} start={18360} duration={660} />
        <Leaf from={[51, 39]} to={[24, 4]} width={-11} start={18920} duration={560} shape="narrow" tone={.83} reverse />
        <Line d="M57 48Q62 55 77 34" width={1.35} start={19330} duration={475} />
        <Leaf from={[65, 48]} to={[81, 3]} width={12} start={19610} duration={560} />
        <Leaf from={[72, 40]} to={[134, 14]} width={15} start={20170} duration={825} shape="curl" />
      </g>
    </>
  );
}

function Bamboo({ visible }: { visible: boolean }) {
  return (
    <div className={visible ? "about-bamboo" : "about-bamboo invisible"} aria-hidden="true">
      <svg viewBox="0 0 240 610" preserveAspectRatio="none" focusable="false">
        <defs>
          <filter id="bamboo-cane-wash" filterUnits="userSpaceOnUse" x="-14" y="48" width="120" height="610">
            <feGaussianBlur stdDeviation="2 5" />
          </filter>
          <filter id="bamboo-leaf-wash" filterUnits="userSpaceOnUse" x="-30" y="-40" width="160" height="75">
            <feGaussianBlur stdDeviation="4 2" />
          </filter>
          <linearGradient id="bamboo-cane" x1=".19" y1=".5" x2=".72" y2=".72">
            <stop stopColor="currentColor" />
            <stop offset=".24" stopColor="var(--jade)" />
            <stop offset=".45" stopColor="var(--jade)" stopOpacity=".69" />
            <stop offset=".73" stopColor="var(--jade)" stopOpacity=".48" />
            <stop offset=".92" stopColor="var(--jade)" stopOpacity=".6" />
            <stop offset="1" stopColor="currentColor" stopOpacity=".85" />
          </linearGradient>
          <linearGradient id="bamboo-leaf" x2=".9" y2=".3">
            <stop stopColor="currentColor" />
            <stop offset=".64" stopColor="var(--jade)" stopOpacity=".81" />
            <stop offset="1" stopColor="currentColor" />
          </linearGradient>
          <linearGradient id="bamboo-shoot" className="shoot" x2=".8" y2=".4">
            <stop stopColor="currentColor" />
            <stop offset="1" stopColor="var(--jade)" />
          </linearGradient>
        </defs>

        <LowerCane />
        <LowerBranch />
        <MiddleCane />
        <Crown />
      </svg>
    </div>
  );
}
