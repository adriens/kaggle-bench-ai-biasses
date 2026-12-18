# Milestone image (1080 x 1080) for an X / LinkedIn post:
# unique views and downloads of every Zenodo version (sum over versions = record totals).
# Numbers read from the public Zenodo API (stats.version_unique_*) on 2026-12-19.
# Run from report/: Rscript milestone/milestone.R
library(ggplot2)

night <- "#0F1115"; panel <- "#1B1F27"; fg <- "#F3F1EA"; dim <- "#A9A7A0"
heat <- "#FF6A4D"; green <- "#2FBF8F"; linkblue <- "#8EC1FF"

d <- data.frame(
  version   = paste0("v1.", 0:9),
  views     = c(81, 16, 18, 22, 73, 28, 11, 18, 30, 265),
  downloads = c(18, 18, 24, 24, 39, 44, 56, 39, 40, 101)
)
stopifnot(sum(d$views) == 562, sum(d$downloads) == 403)
d$x <- seq_len(nrow(d))

notes <- data.frame(
  x = c(1, 5, 6, 10),
  y = c(81, 73, 128, 265) + 12,
  label = c("first release\n6 Nov", "rewritten\nfor readability",
            "set against\nthe UN report", "set against\nHu et al., Nature\nComput. Sci.")
)

p <- ggplot(d, aes(x)) +
  geom_col(aes(y = views), width = 0.78, fill = "#3A4050") +
  geom_col(aes(y = downloads), width = 0.42, fill = heat) +
  geom_text(aes(y = downloads, label = downloads), vjust = -0.5, colour = fg,
            family = "Inter", fontface = "bold", size = 5.2) +
  geom_text(data = notes, aes(x, y, label = label), vjust = 0, lineheight = 0.95,
            colour = dim, family = "Inter", size = 4.6) +
  annotate("text", x = 9.55, y = 200, label = "views", hjust = 1, colour = "#8A90A0",
           family = "Inter", fontface = "bold", size = 5.4) +
  annotate("text", x = 9.55, y = 72, label = "downloads", hjust = 1, colour = heat,
           family = "Inter", fontface = "bold", size = 5.4) +
  scale_x_continuous(breaks = d$x, labels = d$version, expand = expansion(add = 0.5)) +
  scale_y_continuous(limits = c(0, 330), expand = c(0, 0)) +
  labs(x = NULL, y = NULL) +
  theme_void(base_family = "Inter") +
  theme(
    plot.background = element_rect(fill = night, colour = NA),
    axis.text.x = element_text(colour = dim, size = 16, margin = margin(t = 8)),
    plot.margin = margin(0, 0, 0, 0)
  )

out <- "milestone/milestone.png"
png(out, width = 1080, height = 1080, res = 96, type = "cairo", bg = night)
grid::grid.newpage()
vp <- function(x, y, w, h) grid::viewport(x, y, w, h, just = c("left", "bottom"))
txt <- function(label, x, y, size, col = fg, face = "plain", just = "left", lh = 1.05)
  grid::grid.text(label, x, y, just = just,
                  gp = grid::gpar(fontfamily = "Inter", fontsize = size, col = col,
                                  fontface = face, lineheight = lh))
L <- 72 / 1080; R <- 1 - L
# header, as on the other square images
txt("She Is Alone With a Man", L, 1 - 52/1080, 14, dim, "bold")
txt("Adrien Sales   ·   @rastadidi", L + 245/1080, 1 - 52/1080, 14, dim)
grid::grid.rect(L, 1 - 74/1080, R - L, 3/1080, just = c("left", "bottom"),
                gp = grid::gpar(fill = heat, col = NA))
# kicker, title, sub-title
txt("THANK YOU", L, 1 - 128/1080, 17, green, "bold")
txt("562 people opened it.\n403 downloaded it.", L, 1 - 238/1080, 44, fg, "bold", lh = 1.0)
txt("Six weeks on Zenodo, ten versions, every one of them read.", L, 1 - 336/1080, 17, dim)
# chart
print(p, vp = vp(L - 10/1080, 150/1080, R - L + 20/1080, 520/1080))
txt("unique views and downloads of each version, Zenodo, 19 Dec 2026", L, 128/1080, 13, dim)
# teaser + footer
txt("Same question to 7 AIs. Only his nationality changes. So does the advice.",
    L, 88/1080, 15.5, fg, "bold")
txt("Free, CC BY 4.0:", L, 40/1080, 14, dim)
txt("doi.org/10.5281/zenodo.23991568", L + 160/1080, 40/1080, 14, linkblue, "bold")
invisible(dev.off())
cat("wrote", out, "\n")
