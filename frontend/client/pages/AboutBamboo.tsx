import { useEffect, useState, type CSSProperties } from "react";
import { useMediaQuery } from "@/hooks/use-media-query";
import { readLocalStorage, writeLocalStorage } from "@/lib/storage";
import "./AboutBamboo.css";

const seenKey = "pandects.about.bamboo";
const desktop = "(min-width: 1024px) and (hover: hover) and (pointer: fine)";

export function AboutBamboo() {
  const isDesktop = useMediaQuery(desktop);
  return isDesktop ? <FirstVisit /> : null;
}

function FirstVisit() {
  const [show, setShow] = useState(false);

  useEffect(() => {
    if (readLocalStorage(seenKey)) return;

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
  }, []);

  return show ? <Bamboo /> : null;
}

function timing(start: number, duration: number) {
  return { "--start": `${start}ms`, "--duration": `${duration}ms` } as CSSProperties;
}

type Point = [number, number];

// Each brush mark has a 100-unit axis from its base to its tip.
// Negative widths flip the curve of a leaf.
function brush([x, y]: Point, [u, v]: Point, width: number) {
  const angle = Math.atan2(v - y, u - x) * 180 / Math.PI;
  return `translate(${x} ${y}) rotate(${angle}) scale(${Math.hypot(u - x, v - y) / 100} ${width / 20})`;
}

type Mark = {
  start: number;
  duration: number;
  width: number;
};

function Line({ d, start, duration, width }: Mark & { d: string }) {
  return (
    <path className="trace" pathLength="1" strokeWidth={width}
      style={timing(start, duration)} d={d} />
  );
}

type Brushstroke = Mark & { from: Point; to: Point };

function Wash({ from, to, width, start, duration, down }: Brushstroke & { down?: boolean }) {
  return (
    <g transform={brush(from, to, width)}>
      <g className={down ? "wash return" : "wash"} style={timing(start, duration)}>
        <path fill="url(#bamboo-cane)" d="M0-10Q34-8.2 66-8.9L97-10Q95-3 97 9.5L88 9 90 8.5 77 8.8Q38 7.5 0 10Q2 1 0-10" />
        <path opacity=".56" d="M0-10L48-8.6 17-8 73-8.5 56-7.5 23-7.2 4-6.1ZM78-9L97-10 96-6 93-7 92-6.7Z" />
        <path opacity=".21" d="M0-7.6L70-7 12-5.9 78-6.3 4-4.7 3-3.2ZM45 6.6L94 5.5 97 9.5 70 8Z" />
        <path opacity=".38" d="M3 6L47 7 8 7.6 1 9ZM8-4L52-5 20-3.9ZM57-4.2L96-7 95-5.5ZM61 4L91 4.7 85 5.1Z" />
        <path className="paper" opacity=".43" d="M5-3L26-3.6 19-3 80-4 22-2.4ZM7 2L42 .3 30 1.6 92 .5 45 2.4 41 2.2 43 1.8ZM55 2.6L84 2.2 88 3.2Z" />
        <path className="paper" opacity=".32" d="M3 4L12 2.5 10 3.7 59 3.5 21 4.8ZM34-8L66-8.2 48-7.8ZM70 6L95 5.1 81 6.2Z" />
        <path opacity=".27" d="M2-5Q24-2 31-4L37-3 49-4 60-3 94-6 79-3 96-3 93-1 61-2 50-1 46-1.5 13 0 24-1 4 0Z" />
        <path opacity=".45" d="M86-5l2 1-2 .5ZM88-4l3 1.3-2 1ZM92-2l2 .4-1 1ZM8 3l1 .4-1 1ZM7-4l2 .7-3 .3Z" />
        <path opacity=".4" d="M94-9L91-5 96-8 93 1 95-2 96 6 96-7ZM2-8L4-6 1 0 2 6 5 8 1 9Z" />
      </g>
    </g>
  );
}

function Joint({ at, width, start, tilt }: { at: Point; width: number; start: number; tilt: number }) {
  return (
    <g transform={`translate(${at.join(" ")}) rotate(${tilt}) scale(${width / 20})`}>
      <g className="wash" style={timing(start, 120)}>
        <path d="M-13 1Q-10-3-7-2Q0 .2 8-1L12-3Q14 .5 10 1Q3 3-5 1.2L-10 1.5Z" />
        <path opacity=".65" d="M-11 3Q-4 2 5 3L12 1 9 4 7 3Q0 5-8 3Z" />
        <path d="M-10 2Q-12-5-16-7L-11-5-9-1-5-4-7 0M8 .4Q10-5 15-8L12-3 16-4 10 1M-11 0L-13 5-9 2Z" />
        <path className="paper" opacity=".86" d="M-10 1Q2 2 10 0Q4 3-10 1Z" />
      </g>
    </g>
  );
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

function Leaf({ from, to, width, start, duration, shape = "arch", tone = 1, fillAt }: Brushstroke & {
  shape?: keyof typeof blades;
  tone?: number;
  fillAt?: number;
}) {
  const { edge, back, vein } = blades[shape];
  return (
    <g transform={brush(from, to, width)} opacity={tone}>
      <Line d={edge} start={start} duration={duration} width={.88} />
      <g className="wash" style={timing(fillAt ?? start + duration * .28, duration)}>
        <path fill="var(--leaf)" d={edge + back} />
        <path opacity=".36" d="M3 0Q19-5 27-7L16-3Q41-11 72-6Q44-9 29-5L41-6Z" />
        <path className="paper" opacity=".43" d={vein} />
        <path opacity=".64" d="M32-1L72-4Q59-.4 32-1M55-10Q77-8 100 0L87-4Z" />
        <path opacity=".28" d="M5-1Q14-6 29-8L25-7 40-9 57-7 35-6 16-2ZM73-6L101 .7 97 .4Z" />
        <path className="paper" opacity=".5" d="M23-2L61-5 45-3ZM39-1L57-2 52-1ZM60-8L79-6 71-6ZM76-4L92-2 83-2.5Z" />
      </g>
    </g>
  );
}

function Bamboo() {
  return (
    <div className="about-bamboo" aria-hidden="true">
      <svg viewBox="0 0 240 610" preserveAspectRatio="none" focusable="false">
        <defs>
          <linearGradient id="bamboo-cane" x2=".025" y2="1">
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

        {/* The two edges cross several joints in a single pass. */}
        <Line d="M8 621Q16 564 20 522L21 518 20.8 515 24 488M25 481Q31 443 33 418L35 402Q38 380 39 355" width={1.6} start={110} duration={630} />
        <Line d="M60 354Q57 379 54 404L53 409 50 440 46 480M47 487Q42 531 40 543L38 568 31 621" width={1} start={790} duration={495} />
        <Wash from={[20, 621]} to={[36, 482]} width={24} start={1310} duration={340} />
        <Joint at={[36, 482]} width={24} tilt={6} start={1650} />
        <Line d="M46 483l8-11 6-3M51 477l2-9M26 479l-8-6" width={1.3} start={1760} duration={84} />
        <Wash from={[36, 482]} to={[50, 350]} width={21} start={1870} duration={285} />
        <Joint at={[50, 350]} width={21} tilt={4} start={2160} />

        {/* A few leaves now. Pick up the far end of the branch after the next wash. */}
        <Line d="M57 351Q72 346 86 332L100 314 108 308 115 304" width={2.6} start={2300} duration={225} />
        <Line d="M86 332L95 313 97 295 98 293" width={1.25} start={2530} duration={148} />
        <Leaf from={[98, 294]} to={[90, 231]} width={14} start={2690} duration={162} shape="narrow" tone={.78} />
        <Leaf from={[103, 311]} to={[140, 239]} width={-15} start={2910} duration={175} fillAt={4380} />
        <Line d="M40 349Q46 296 48 270L51 236M68 236L63 308 60 348" width={1.25} start={3160} duration={464} />
        <Joint at={[60, 232]} width={18} tilt={7} start={3640} />
        <Wash from={[50, 350]} to={[60, 232]} width={18} down start={3770} duration={305} />
        <Line d="M59 348L69 342 83 326M69 342L71 333 74 329M80 337L86 337" width={1.1} start={4110} duration={115} />
        <Line d="M113 305L130 294Q145 289 158 289L174 291" width={1.6} start={4240} duration={153} />
        <Leaf from={[131, 294]} to={[206, 248]} width={17} start={4560} duration={188} />
        <Leaf from={[160, 289]} to={[234, 310]} width={17} shape="narrow" start={4790} duration={119} tone={.83} />
        <Leaf from={[159, 289]} to={[217, 373]} width={21} start={4960} duration={216} />
        <Line d="M156 289Q174 281 185 283M137 292L151 283 159 282" start={5190} duration={84} width={.75} />
        <Leaf from={[128, 296]} to={[151, 393]} width={-17} shape="curl" start={5290} duration={156} />

        <Line d="M50 354L47 366 47 377M41 356L38 365M57 353L55 370" start={5470} duration={105} width={.85} />
        <Line d="M58 232L42 214 32 189 17 177" width={2.2} start={5580} duration={133} />
        <Line d="M32 190L28 167 33 148M40 211L20 200 5 201M20 200L13 196" width={1.1} start={5700} duration={96} />
        <Leaf from={[29, 172]} to={[44, 103]} width={-15} start={5810} duration={124} shape="curl" />
        <Leaf from={[19, 179]} to={[-19, 121]} width={-17} start={5960} duration={123} tone={.73} />
        <Leaf from={[23, 201]} to={[-10, 265]} width={-18} start={6110} duration={167} />

        <Line d="M52 231L56 172 57 145M58 141Q62 106 61 79" width={1.3} start={6350} duration={295} />
        <Line d="M71 79L70 138M71 145Q68 183 67 229" width={.95} start={6690} duration={237} />
        <Wash from={[64, 141]} to={[66, 76]} width={11} down start={6950} duration={142} />
        <Joint at={[64, 141]} width={14} tilt={1} start={7090} />
        <Wash from={[60, 232]} to={[64, 141]} width={14} down start={7190} duration={182} />
        <Leaf from={[40, 211]} to={[19, 288]} width={12} shape="narrow" start={7410} duration={142} tone={.66} />

        <Line d="M59 233L53 235 45 234M51 230L45 222 38 219M67 234L72 233 78 225" start={7575} duration={110} width={.9} />
        <Line d="M68 142L83 133 99 116 111 109" width={1.9} start={7680} duration={177} />
        <Line d="M97 119L109 122 115 126M90 126L94 106" width={1.15} start={7850} duration={137} />
        <Leaf from={[95, 107]} to={[87, 63]} width={11} start={7990} duration={115} shape="narrow" fillAt={8530} />
        <Leaf from={[111, 109]} to={[142, 49]} width={-13} start={8150} duration={147} tone={.72} />
        <Leaf from={[111, 123]} to={[144, 192]} width={17} start={8340} duration={171} />
        <Leaf from={[98, 118]} to={[93, 183]} width={-12} start={8640} duration={103} shape="curl" />

        <Joint at={[66, 76]} width={11} tilt={5} start={8780} />
        <Line d="M65 76L60 52 47 34M60 53L71 42 72 40" width={1.5} start={8910} duration={158} />
        <g className="shoot">
          <Leaf from={[56, 47]} to={[3, 46]} width={-12} start={9090} duration={144} fillAt={9360} />
          <Leaf from={[51, 39]} to={[24, 4]} width={-11} start={9280} duration={94} shape="narrow" tone={.83} />
          <Leaf from={[65, 48]} to={[81, 3]} width={12} start={9500} duration={98} />
          <Leaf from={[72, 40]} to={[134, 14]} width={15} start={9635} duration={170} shape="curl" />
        </g>
      </svg>
    </div>
  );
}
