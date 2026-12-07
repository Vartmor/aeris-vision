import { useId, useState } from 'react';
import { motion, useMotionValue, useTransform } from 'framer-motion';

type SceneCompareProps = {
  image: string;
  compactImage: string;
  modelImage: string;
};

export default function SceneCompare({ image, compactImage, modelImage }: SceneCompareProps) {
  const sliderId = useId();
  const [value, setValue] = useState(54);
  const progress = useMotionValue(54);
  const clipPath = useTransform(progress, (percent) => `inset(0 0 0 ${percent}%)`);
  const left = useTransform(progress, (percent) => `${percent}%`);

  return (
    <div className="compare-frame" data-visual>
      <div className="frame-header">
        <span><i aria-hidden="true" /> Narrowsburg, NY · 2019</span>
        <label htmlFor={sliderId}>Görüntü ayırıcı</label>
      </div>
      <div className="compare-scene">
        <img src={image}
          srcSet={`${compactImage} 724w, ${image} 1448w`}
          sizes="(max-width: 740px) calc(100vw - max(44px, 10vw)), (max-width: 900px) calc(58vw - 22px), (max-width: 1422px) 53vw, 750px"
          width="1448" height="1086" loading="lazy" decoding="async"
          alt="Narrowsburg’da Delaware Nehri kıyısındaki binaların hava fotoğrafı" />
        <motion.img className="compare-output" src={modelImage} style={{ clipPath }}
          width="1448" height="1086" loading="lazy" decoding="async"
          alt="Aynı Narrowsburg fotoğrafında renkli hasar tahminleri ve beyaz inceleme kutuları" />
        <span className="compare-label compare-label--image">Hava fotoğrafı</span>
        <span className="compare-label compare-label--mask">Model çıktısı</span>
        <motion.div className="compare-divider" style={{ left }} aria-hidden="true">
          <span>‹ ›</span>
        </motion.div>
        <input id={sliderId} className="compare-input" type="range" min="0" max="100" value={value}
          aria-valuetext={`Ayırıcı yüzde ${value}`}
          onChange={(event) => {
            const next = Number(event.target.value);
            setValue(next);
            progress.set(next);
          }} />
      </div>
      <div className="frame-legend">
        <span><b className="legend-mask" aria-hidden="true" /> Hasar tahmini</span>
        <span><b className="legend-review" aria-hidden="true" /> İncelemeye ayrılan aday</span>
      </div>
    </div>
  );
}
