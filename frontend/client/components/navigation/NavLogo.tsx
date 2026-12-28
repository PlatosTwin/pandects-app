import logo128Webp from "../../../assets/logo-128.webp";
import logo256Webp from "../../../assets/logo-256.webp";
import logo128Png from "../../../assets/logo-128.png";
import logo256Png from "../../../assets/logo-256.png";

export function NavLogo({ pandaTarget }: { pandaTarget?: string }) {
  return (
    <picture>
      <source
        srcSet={`${logo128Webp} 128w, ${logo256Webp} 256w`}
        sizes="32px"
        type="image/webp"
      />
      <img
        src={logo128Png}
        alt=""
        data-panda-target={pandaTarget}
        width={32}
        height={32}
        srcSet={`${logo128Png} 128w, ${logo256Png} 256w`}
        sizes="32px"
        decoding="async"
        className="relative z-10 size-[30px] rounded-lg min-[701px]:size-8 object-cover ring-1 ring-border"
      />
    </picture>
  );
}
