import { useEffect, useId, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { useMediaQuery } from "@/hooks/use-media-query";
import { readLocalStorage, writeLocalStorage } from "@/lib/storage";
import { listenForWind } from "./bamboo-wind";
import "./AboutBamboo.css";

const visitKey = "pandects.about.bamboo";
const interval = 5;
const desktop = "(min-width: 1024px) and (hover: hover) and (pointer: fine)";

export function AboutBamboo() {
  const isDesktop = useMediaQuery(desktop);
  const counted = useRef(false);
  const [show, setShow] = useState(false);

  useEffect(() => {
    if (!isDesktop || counted.current) return;

    let cancelled = false;
    const recordVisit = () => {
      if (cancelled || counted.current) return;
      counted.current = true;

      // Remember only the position in the cycle. Zero starts visits 1, 6, 11, …
      const saved = Number(readLocalStorage(visitKey));
      const position = Number.isInteger(saved) && saved >= 0 && saved < interval ? saved : 0;
      const next = String((position + 1) % interval);
      writeLocalStorage(visitKey, next);
      // Skip the egg if storage is blocked, so it won't replay on every visit.
      if (position === 0 && readLocalStorage(visitKey) === next) setShow(true);
    };

    const frame = requestAnimationFrame(() => {
      // Two newly opened About tabs can reach the first paint together.
      if (navigator.locks) {
        void navigator.locks.request(visitKey, recordVisit).catch(recordVisit);
      } else {
        recordVisit();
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

function Line({ d, width, start, duration, reverse, wet }: Stroke & { wet?: boolean }) {
  const style = {
    "--start": `${start}ms`,
    "--duration": `${duration}ms`,
    "--offset": reverse ? -1 : 1,
    "--spread": wet ? `${width}px` : undefined,
  } as CSSProperties;
  return (
    <path className={wet ? "trace wet" : "trace"} d={d} pathLength="1" fill="none"
      strokeWidth={width} style={style} />
  );
}

// Stroke overlap controls how much pigment collects on the paper.
// Feather the wet marks inside the mask so the pencil stays sharp.
function Wash({ children, marks }: {
  children: ReactNode;
  marks: ReactNode;
}) {
  const mask = useId();
  return (
    <>
      <mask id={mask} stroke="white" strokeLinecap="round">
        {marks}
      </mask>
      <g mask={`url(#${mask})`}>{children}</g>
    </>
  );
}

function Ink({ children, ...stroke }: Stroke & { children: ReactNode }) {
  return <Wash marks={<Line {...stroke} />}>{children}</Wash>;
}

// The pencil travels up one edge, feels out the knuckles, then comes
// back down the other side. The lighter searching lines stay under the ink.
function Sketch() {
  return (
    <g className="pencil">
      <g className="climb">
        <Line start={60} duration={920} width={1.12}
          d="M8 620Q10 598 13 580L15 568 14.8 564Q21 527 23 489L24 482 26 475Q30 451 31 438L33 425 33 428 36 401Q37 373 40 350L39 346" />
      </g>
      <g opacity=".58">
        <Line start={215} duration={337} width={.78}
          d="M10 596Q18 550 17 548L18 541 22 509 21 526 23 500 22 484" />
        <Line start={470} duration={135} width={1.18}
          d="M22 492L25 479 29 482 34 481 26 481 21 474" />
        <Line start={761} duration={187} width={.72}
          d="M33 439L34 416 37 397 37 381 38 350" />
      </g>
      <Line start={998} duration={165} width={1.34}
        d="M34 343L39 350 38 348Q44 352 56 351L63 348 59 354 48 355 40 353" />
      <g opacity=".56">
        <Line start={1140} duration={180} width={.84}
          d="M57 358L59 351 54 357 55 353 51 359 47 355 41 364 43 354 38 373 40 355 37 363" />
        <Line start={1330} duration={199} width={.82}
          d="M37 379Q35 417 29 446L36 410 33 438 32 441 29 465 34 452 31 473" />
      </g>
      <Line start={1260} duration={329} width={1.04}
        d="M62 349Q56 378 55 393L54 396 50 441Q47 463 48 480L45 483Q39 485 23 480L18 473 25 481 22 487Q32 485 48 488" />
      <Line start={1590} duration={275} width={1.18}
        d="M48 487L43 514Q40 548 37 565L35 589 36 581 32 619" />
      <g opacity=".66">
        <Line start={1845} duration={151} width={.78}
          d="M11 616L17 563 15 571 20 536 19 560 25 515 24 489Q32 486 44 490L40 532" />
        <Line start={1985} duration={115} width={1.38}
          d="M20 488L25 482 29 482 42 484 49 481 57 469 53 474 47 485 50 471" />
        <Line start={2040} duration={93} width={.87} d="M20 469L26 480 29 463 28 474 32 467" />
        <Line start={2120} duration={155} width={.94}
          d="M22 499L25 489 24 496 29 489 25 503 32 490 27 496 24 490 22 508 26 498 20 532" />
      </g>

      <Line start={2270} duration={286} width={1.21}
        d="M38 356L40 348 48 351 62 349Q80 341 90 328L94 314 93 316 98 291" />
      <Line start={2620} duration={125} width={.93} d="M96 311L86 334 76 341 71 343 74 330" />
      <Line start={2740} duration={295} width={1.04}
        d="M86 332L103 311 116 303Q134 290 155 289L174 290 159 289 166 285 184 283" />

      <Line start={3020} duration={98} width={.79} d="M145 292L130 295 136 291 157 282" />
      <Line start={3850} duration={280} width={1.19}
        d="M37 360L41 342 41 332Q48 286 48 266L51 243 50 232 48 227 54 232Q65 235 74 228L70 234 60 236 49 235" />
      <Line start={4135} duration={245} width={.94}
        d="M69 231L67 254 67 251 64 278 64 296 62 307Q60 324 60 348L64 343 60 348 59 331" />
      <Line start={4405} duration={226} width={1.24}
        d="M51 237L56 232 46 219 41 214 30 188 15 174 32 191 28 168 30 158" />
      <Line start={4840} duration={172} width={1.08}
        d="M28 177L33 191 43 214 35 206Q23 198 5 201L13 201 4 195" />

      <Line start={5305} duration={312} width={1.04}
        d="M50 237L54 202 55 185 57 166 57 144 54 139 59 141Q60 105 62 78L59 74 65 77 73 74" />
      <Line start={5660} duration={273} width={.97}
        d="M72 74Q70 92 70 141L61 143 51 136 56 143Q61 146 71 143L69 170 69 169 67 191 67 229L72 225" />
      <Line start={5925} duration={183} width={1.12}
        d="M68 145L86 131 92 122 95 102 90 125 101 115 115 106 99 118Q106 118 117 127" />
      <Line start={6650} duration={156} width={1.25}
        d="M59 79L67 77 75 72 66 77 62 58 56 46 47 33 56 47Q62 56 77 34" />
    </g>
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
    wash: "M-4 1Q27-17 49-13Q68-12 104 1",
    ridge: "M1 0Q24-4 53-6Q78-9 97-1",
    edge: "M0 0Q12-9 21-13Q34-20 53-18L58-17.2 56-18Q79-13 100 0",
    back: "Q82-5 69-4L74-5 51-2 48-2.3Q26 1 12-1Z",
    pencil: "M-2 1Q26-20 46-18L53-19Q71-18 101 .6L93-2Q72-6 51-2L48-2.4Q26 1 6 0L-1 1 2 0Q23-10 48-11",
    vein: "M6-2Q33-14 50-12L38-10Q53-13 82-6Q47-12 27-6Z",
  },
  narrow: {
    wash: "M-3 0Q35-9 61-5L103 .6",
    ridge: "M4-.4Q45 3 67-3L99 0",
    edge: "M0 0Q26-10 44-10.2L42-10.7Q56-11 68-8L100 0",
    back: "Q75-2 58 2C36 7 17-2 0 0",
    pencil: "M0 1Q29-12 43-10L40-10Q61-11 101 0Q71-3 56 2L46 3Q30 3 13 0L-4 1",
    vein: "M9-1Q51-9 77-5L48-5 54-4Z",
  },
  curl: {
    wash: "M-3 0C19 0 29-22 72-7L102 0",
    ridge: "M3 0Q42-5 62-2L99 0",
    edge: "M0 0C14-3 18-16 45-16Q61-16 76-9L73-11 87-4 100 0",
    back: "C76-3 62 2 52 3Q24 4 15-1Z",
    pencil: "M-2 1Q9-1 23-11L29-12Q45-20 68-13L92-2 102 1Q69-4 56 3L48 4Q25 3 1 0L4 0Q31-8 58-9",
    vein: "M6-1Q46-12 82-4L56-6 59-5Q31-6 6-1",
  },
};

type LeafProps = Omit<Stroke, "d"> & {
  from: Point;
  to: Point;
  sketch: number;
  shape?: keyof typeof blades;
  tone?: number;
};

function Leaf({ from, to, width, sketch, start, duration, shape = "arch", tone = 1, reverse }: LeafProps) {
  const { edge, back, pencil, vein, wash, ridge } = blades[shape];
  return (
    <g data-pivot={from.join(" ")} transform={brush(from, to, width)} opacity={tone}>
      <g className="pencil blade">
        <Line d={pencil} start={sketch} duration={Math.max(145, Math.hypot(to[0] - from[0], to[1] - from[1]) * 2.8)}
          width={1.14} />
      </g>
      <g className={reverse ? "inward" : "outward"}>
        <Wash marks={(
          <g filter="url(#bamboo-leaf-wash)">
            <Line wet d={wash} width={29} start={start} duration={duration * .82} reverse={reverse} />
          </g>
        )}>
          <path opacity=".92" fill="var(--leaf)" d={edge + back} />
          <path className="paper" opacity=".43" d={vein} />
        </Wash>
        <Wash marks={(
          <>
            <Line wet d={ridge} width={24} start={start + duration * .23}
              duration={duration * .77} reverse={reverse} />
            <g opacity=".45">
              <Line d={ridge} width={1.6} start={start + 24} duration={duration * .59} reverse={reverse} />
            </g>
          </>
        )}>
          <path opacity=".36" d="M3 0Q19-5 27-7L16-3Q41-11 72-6Q44-9 29-5L41-6Z" />
          <path opacity=".64" d="M32-1L72-4Q59-.4 32-1M55-10Q77-8 100 0L87-4Z" />
          <path opacity=".28" d="M5-1Q14-6 29-8L25-7 40-9 57-7 35-6 16-2ZM73-6L101 .7 97 .4Z" />
          <path className="paper" opacity=".5" d="M23-2L61-5 45-3ZM39-1L57-2 52-1Z" />
        </Wash>
      </g>
    </g>
  );
}

// Roll the brush over the first joint, catch the damp edge on the
// way back and pick up fresh pigment just below the next branch.
function LowerCane() {
  return (
    <>
      <Wash marks={(
        <>
          <g filter="url(#bamboo-cane-wash)">
            <g className="loaded">
              <Line wet d="M18 622C9 596 28 547 31 486S48 393 43 354"
                width={24} start={7510} duration={1090} />
              <Line wet d="M20 622Q29 571 29 545T38 480Q45 459 46 417L53 368"
                width={19} start={7580} duration={1150} />
            </g>
            <g className="lift">
              <Line wet d="M55 353C62 388 41 467 43 480Q47 514 35 545L27 620"
                width={18} start={8250} duration={820} />
              <Line wet d="M29 475Q33 459 37 431" width={12} start={8560} duration={490} />
              <Line wet d="M50 351Q40 340 50 298Q55 272 55 233"
                width={20} start={8835} duration={640} />
              <Line wet d="M64 228C63 288 54 303 56 349"
                width={15} start={9190} duration={505} />
            </g>
          </g>
          <g className="loaded" opacity=".56">
            <Line d="M13 619Q19 560 27 487Q35 426 40 354" width={2.1} start={7510} duration={722} />
            <Line d="M16 623L31 482Q36 424 45 350" width={.92} start={7510} duration={713} />
            <Line d="M23 622Q28 558 36 492T48 367" width={1.43} start={7550} duration={733} />
          </g>
          <g className="lift" opacity=".72">
            <Line d="M58 363Q48 433 45 488L32 615" width={1.27} start={8250} duration={553} />
            <Line d="M52 352Q49 388 38 487T28 591" width={.96} start={8250} duration={525} />
          </g>
        </>
      )}>
        <path fill="url(#bamboo-cane)" d="M8 620C14 574 22 527 23 487Q32 484 48 488Q39 544 33 620Z" />
        <path fill="url(#bamboo-cane)" d="M24 480Q32 431 36 390L39 353Q49 356 61 354C54 394 49 445 47 482Q34 480 24 480" />
        <path className="paper" opacity=".6" d="M21 613L28 548 29 552 39 496 36 518 38 512 26 578 31 546ZM29 601L37 544 34 571ZM34 473L43 401 40 436 46 391 37 462 38 446Z" />
        <path className="paper" opacity=".48" d="M29 512L33 488 32 505ZM41 475L47 410 46 432 55 364 47 443 47 434ZM35 455L37 423 43 387Z" />
        <path fill="url(#bamboo-cane)" d="M39 348Q47 294 51 235Q58 237 69 235L64 290 64 296Q61 314 60 348Q55 351 39 348" />
        <path className="paper" opacity=".55" d="M53 348L55 309 54 313 62 239 61 268 58 286 59 275ZM47 334L51 287 51 300Z" />
      </Wash>
      <Wash marks={(
        <g filter="url(#bamboo-cane-wash)">
          <Line wet d="M12 615Q18 542 28 482L43 355" width={21} start={7740} duration={1150} />
          <Line wet d="M57 353Q48 470 30 611" width={23} start={8360} duration={930} />
          <Line wet d="M42 352L52 235 66 237 62 352" width={18} start={9030} duration={815} />
        </g>
      )}>
        <path opacity=".78" d="M9 613L17 563 15 568Q23 514 22 488L29 487 25 509 26 495 20 547 20 536 13 600Z" />
        <path opacity=".52" d="M24 480L29 453 29 457 38 354 45 356 41 376 42 357 36 410 36 397 29 468 31 448 29 480Z" />
        <path opacity=".38" d="M10 614Q20 541 33 490L21 557 25 547 16 611ZM25 479L35 430 33 459 42 379 47 354 38 439 38 429 33 476Z" />
        <path opacity=".54" d="M32 616Q37 559 48 486L44 495 40 520 43 507 36 564ZM46 481Q48 446 54 398L49 461 56 385 60 354 61 355Z" />
        <path opacity=".65" d="M22 491L34 489 27 494 33 492 25 499ZM37 357L48 355 42 359 40 364ZM32 512l1-6 .4 3ZM43 476l2-6-.5 7ZM29 469l2-4 .5 3Z" />
        <path opacity=".69" d="M39 348Q43 330 50 235L55 236 52 246 52 241 48 290 47 282 45 325 44 319 43 347ZM60 348L68 235 69 239 64 311Z" />
        <path opacity=".42" d="M50 349L52 320 48 336 55 237 58 245 53 284 54 262ZM59 346L60 320 68 239 63 320 63 304Z" />
        <path opacity=".5" d="M39 347L41 337 43 342 44 339 43 346ZM50 238L61 237 54 241 56 240 52 245Z" />
        <path opacity=".21" d="M12 598L16 578 14 593 20 548 17 566 19 548 17 552 15 573ZM26 473L36 407 32 451 31 444 31 456ZM43 337L44 314 45 317 45 306 54 244 50 293 49 289Z" />
      </Wash>

      <Ink d="M10 477Q36 487 63 478" width={26} start={8585} duration={206}>
        <path d="M21 482Q25 478 29 480C35 482 46 483 50 480L48 484Q43 487 29 483L23 485Z" />
        <path d="M26 481L16 471 21 473 26 479 29 477 28 481M44 484Q49 474 60 468L54 474 52 480 50 479 47 485M24 484L20 490 22 484Z" />
        <path opacity=".67" d="M23 486Q35 484 47 488L43 489 34 487 32 488Z" />
      </Ink>
      <Line d="M46 483Q52 473 54 465" width={1.05} start={8700} duration={192} />
      <Ink d="M22 347Q49 355 74 348" width={21} start={8880} duration={282}>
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
      <Ink d="M51 353Q78 342 91 321Q96 306 98 291" width={14} start={9220} duration={290}>
        <path d="M56 350Q77 341 87 330L92 318 93 313 95 312 98 290 96 315 89 332Q74 347 55 353Z" />
        <path d="M67 346L74 329 72 339 83 327 76 338 69 346ZM80 337l7-1-4 2Z" />
      </Ink>
      <Leaf from={[98, 294]} to={[90, 231]} width={14} sketch={2510} start={9350} duration={590} shape="narrow" tone={.78} />
      <Line d="M87 331Q96 315 104 310L114 304" width={1.15} start={9530} duration={201} />
      <Leaf from={[103, 311]} to={[140, 239]} width={-15} sketch={2830} start={9535} duration={515} />
      <Ink d="M83 334Q111 296 155 288L183 291" width={18} start={9650} duration={332}>
        <path d="M85 331Q96 316 103 309L113 304Q140 282 181 292L160 290 155 291Q132 291 115 306L110 307Q102 312 89 332Z" />
        <path d="M131 295Q142 284 160 282L148 286 138 293ZM158 289Q176 279 187 284Q173 282 158 290Z" />
      </Ink>
      <Leaf from={[131, 294]} to={[206, 248]} width={17} sketch={3040} start={9870} duration={606} reverse />
      <Leaf from={[160, 289]} to={[234, 310]} width={17} sketch={3265} start={10080} duration={515} shape="narrow" tone={.83} />
      <Leaf from={[159, 289]} to={[217, 373]} width={21} sketch={3430} start={10220} duration={678} />
      <Leaf from={[128, 296]} to={[151, 393]} width={-17} sketch={3640} start={10440} duration={614} shape="curl" reverse />
    </>
  );
}

function LeftBranch() {
  return (
    <>
      <Ink d="M78 229Q53 236 41 227" width={18} start={10510} duration={215}>
        <path d="M47 233L53 230Q60 233 68 231L75 227 69 234Q63 235 54 233ZM65 233L69 226 68 231 77 224 72 231ZM52 233L47 226 54 231Z" />
        <path opacity=".64" d="M49 236L54 234 63 236 69 234 65 237 55 236Z" />
      </Ink>

      <Ink d="M65 238Q45 225 33 192L23 167" width={23} start={10855} duration={311}>
        <path d="M57 234L41 214 31 190 13 173 32 187 38 199 44 214 57 225Z" />
        <path d="M48 223L37 219 44 220 51 224ZM31 189L27 166 31 158 29 168 34 193Z" />
      </Ink>
      <Leaf from={[29, 172]} to={[44, 103]} width={-15} sketch={4620} start={11000} duration={508} shape="curl" reverse />
      <Leaf from={[19, 179]} to={[-19, 121]} width={-17} sketch={4800} start={11155} duration={475} tone={.73} />
      <Line d="M39 211Q20 198 4 201" start={11210} duration={201} width={1.18} />
      <Leaf from={[23, 201]} to={[-10, 265]} width={-18} sketch={4990} start={11350} duration={445} />
      <Leaf from={[40, 211]} to={[19, 288]} width={12} shape="narrow" sketch={5130} start={11480} duration={578} tone={.66} />
    </>
  );
}

function Crown() {
  return (
    <>
      <Wash marks={(
        <g filter="url(#bamboo-cane-wash)">
          <Line wet d="M64 234Q53 207 63 143T65 77" width={19} start={10510} duration={809} />
          <Line wet d="M54 231Q59 190 60 144" width={10} start={10580} duration={602} />
          <Line wet d="M71 76Q69 125 63 170L64 230" width={12} start={10970} duration={542} />
        </g>
      )}>
        <path fill="url(#bamboo-cane)" d="M51 231Q56 176 57 144Q62 146 71 143L68 183 68 193 67 230Q60 233 51 231M57 140L61 78Q65 80 72 77L70 106 70 139Q65 142 57 140" />
        <path opacity=".72" d="M51 230L57 144 60 145 57 185 57 171 55 215 56 205 54 230ZM57 139L61 80 64 78 60 111 61 105 60 140ZM65 229L71 144 69 203 69 191 67 230Z" />
        <path opacity=".44" d="M54 231L60 163 61 177 61 155 58 216 62 183 57 230ZM67 140L72 77 69 140Z" />
        <path className="paper" opacity=".57" d="M59 225L64 167 63 192 60 218ZM62 139L64 106 67 83 66 107 65 97Z" />
      </Wash>
      <Ink d="M50 138Q63 146 79 138" width={18} start={10942} duration={232}>
        <path d="M54 144L56 140Q64 141 72 138L69 143 62 144ZM58 142L50 136 56 138 60 143M68 142L73 134 72 141Z" />
      </Ink>
      <Line d="M71 78Q68 107 70 139" width={.86} start={11010} duration={220} />
      <Ink d="M65 145Q93 125 116 104" width={16} start={11480} duration={270}>
        <path d="M66 142L82 132 99 115 115 106 110 111 100 117 84 134 70 144Z" />
      </Ink>
      <Line d="M84 132L91 123Q93 115 94 103" width={1.25} start={11525} duration={188} />
      <Leaf from={[95, 107]} to={[87, 63]} width={11} sketch={6070} start={11655} duration={437} shape="narrow" />
      <Leaf from={[111, 109]} to={[142, 49]} width={-13} sketch={6170} start={11760} duration={521} tone={.72} reverse />
      <Line d="M98 117Q110 120 115 126" width={1.2} start={11875} duration={172} />
      <Leaf from={[111, 123]} to={[144, 192]} width={17} sketch={6345} start={11978} duration={528} />
      <Leaf from={[98, 118]} to={[93, 183]} width={-12} sketch={6490} start={12168} duration={428} shape="curl" />

      <Ink d="M81 73Q66 80 54 73" width={13} start={12210} duration={196}>
        <path d="M58 77Q63 73 73 75L71 77 65 78ZM62 76L56 71 61 73 65 77M69 76L75 71 72 76Z" />
      </Ink>
      <Line d="M65 76Q61 49 47 34" width={1.55} start={12270} duration={210} />
      <g className="shoot">
        <Leaf from={[56, 47]} to={[3, 46]} width={-12} sketch={6760} start={12333} duration={440} />
        <Leaf from={[51, 39]} to={[24, 4]} width={-11} sketch={6900} start={12445} duration={394} shape="narrow" tone={.83} reverse />
        <Line d="M57 48Q62 55 77 34" width={1.35} start={12470} duration={191} />
        <Leaf from={[65, 48]} to={[81, 3]} width={12} sketch={7010} start={12587} duration={430} />
        <Leaf from={[72, 40]} to={[134, 14]} width={15} sketch={7105} start={12667} duration={487} shape="curl" />
      </g>
    </>
  );
}

function Bamboo({ visible }: { visible: boolean }) {
  const svg = useRef<SVGSVGElement>(null);
  const allowMotion = useMediaQuery("(prefers-reduced-motion: no-preference)");
  useEffect(() => {
    if (visible && allowMotion && svg.current) return listenForWind(svg.current);
  }, [visible, allowMotion]);

  return (
    <div className={visible ? "about-bamboo" : "about-bamboo invisible"} aria-hidden="true">
      <svg ref={svg} viewBox="0 0 240 610" preserveAspectRatio="none" focusable="false">
        <defs>
          <pattern id="bamboo-graphite" width="13" height="11" patternUnits="userSpaceOnUse">
            <rect width="13" height="11" fill="var(--graphite)" opacity=".6" />
            <path fill="var(--graphite)" d="M0 1L4 0 1 3 7 1 6 5 9 4 8 6 3 8 5 5 0 6ZM8 0L9 2 13 0V4L11 3ZM0 10L2 8 6 9 3 11ZM9 9L13 5 12 10Z" />
          </pattern>
          <filter id="bamboo-cane-wash" filterUnits="userSpaceOnUse" x="-14" y="48" width="120" height="610">
            <feGaussianBlur stdDeviation="1.55 4.2" />
          </filter>
          <filter id="bamboo-leaf-wash" filterUnits="userSpaceOnUse" x="-30" y="-40" width="160" height="75">
            <feGaussianBlur stdDeviation="2.2 1.7" />
          </filter>
          <linearGradient id="bamboo-cane" x1=".11" y1=".5" x2=".87" y2=".68">
            <stop stopColor="currentColor" />
            <stop offset=".23" stopColor="var(--jade)" stopOpacity=".87" />
            <stop offset=".46" stopColor="var(--jade)" stopOpacity=".72" />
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

        <Sketch />
        <LowerCane />
        <LowerBranch />
        <LeftBranch />
        <Crown />
      </svg>
    </div>
  );
}
