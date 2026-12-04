MegaDetector finds the animal in a trail-camera photo, and a fine-tuned ResNet-50 names it as one of 12 species, with house cat vs. bobcat as the spotlight pair.

- **Try the app:** [huggingface.co/spaces/idaroselm/mild-vs-wild](https://huggingface.co/spaces/idaroselm/mild-vs-wild)
- **Read the report:** [Mild vs. Wild final report](report/Mild_vs_Wild_Report.md)
- **Code and experiment log:** [github.com/idaroselm/mild-vs-wild](https://github.com/idaroselm/mild-vs-wild)

![Pipeline: photo, MegaDetector, crop, fine-tuned ResNet-50, top-3 species with Grad-CAM](report/figures/pipeline.png)

## Results at a glance

On cameras never seen in training, the pipeline reaches macro-F1 0.587 (95% CI 0.576–0.596), up from 0.330 for a frozen-feature baseline. On an independent Felidae Conservation Fund test set from 204 Bay Area cameras, released after the detector was built, it scores 0.549.

![Seen vs. unseen camera macro-F1 for five models](report/figures/results_dumbbell.png)

Built by Ida Metiam for DS 5660 Deep Learning, Vanderbilt University, Fall 2026.
