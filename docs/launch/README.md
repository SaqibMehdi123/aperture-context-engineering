# Launch kit

Drafts for announcing the open-source release. Fill in every `[TODO]`
before posting. Above all, add a real-model result from
`bench/live_bench.py`: a launch post with one live number beats one
without.

| File | Where | When |
|---|---|---|
| `security-writeup.md` | Your blog, dev.to or Hashnode, then linked from the others | First. It is the most shareable piece. |
| `show-hn.md` | news.ycombinator.com/submit | Tue-Thu morning US time, after the blog post is up |
| `reddit.md` | r/LocalLLaMA, r/LangChain, r/ClaudeAI (one post per day, adapted) | The days after HN |

Checklist before posting:

- [ ] PR merged; CI badge is green on `main`
- [ ] `pip install aperture-lite` works (PyPI trusted publishing, tag `v0.10.0`)
- [ ] At least one live bench table in `results/` and linked from the README
- [ ] Repo description and topics set; Discussions enabled; private vulnerability reporting enabled
- [ ] 3-5 issues labelled `good first issue` (see ROADMAP.md)
