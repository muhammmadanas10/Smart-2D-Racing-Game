# Sounds and music the game uses

Drop files in `assets/sounds/` (music and the big event effects) or
`assets/sounds/sfx/` (the five short UI/start sounds). Any of `.ogg`, `.mp3`,
`.wav` or `.flac` works; `.ogg`/`.mp3` win over a `.wav` with the same name.
Missing files are simply silent. Press **M** anywhere to mute/unmute.

Keep a note of where every file came from (site + licence): it belongs in the
README acknowledgements.

## Music

The game loops these four songs on every screen. During a race the playlist keeps
playing as a quiet bed under the engine sounds: its level is scaled to **20% of the
MUSIC VOLUME setting** (so the default 45% plays at about 9%), and it returns to the
full set level on the results screen. The main-menu SOUND OPTIONS panel shows the
current track, lets you skip with `<` / `>`, and adjusts music/SFX volume.

| File stem | Display name |
|---|---|
| `BANNERS - Shine A Light - BannersVEVO` | BANNERS - Shine A Light |
| `BANNERS - Someone To You - BannersVEVO` | BANNERS - Someone To You |
| `Naruto Shippuden Opening 16  Silhouette by KANA-BOON - Crunchyroll` | KANA-BOON - Silhouette (Naruto OP 16) |
| `TI presents The PC - Da Ya Thang - Need for Speed Most Wanted Soundtrack - 1080p - Julius` | TI presents The PC - Da Ya Thang |

## Effects

| Logical name | File stem | When |
|---|---|---|
| `engine_loop` | `My Car` | your engine bed, under the race (looped) |
| `other_engines` | `Other Cars` | opponents' engine bed (looped, quieter) |
| `engine_start` | `Engine starting` | start-light sequence, trimmed to 3.4 s |
| `retire` | `Engine Faliure` | a car retires (DNF) |
| `pit_refuel` | `Fuel refill` | pit stop, looped for the stop duration |
| `nitro_fire` | `Turbo Nitrous High Quality Loop - Audio Nations` | nitro boost, trimmed to the boost duration |
| `pickup_nitro` | `Nitrous Equipment` | a car collects a nitro bottle |
| `road_closed` | `Road Closed Warning` | route-decision prompt, looped for the 12 s window |
| `crowd_cheer` | `Crowd Cheering` | finish, results and champion screens |
| `victory` | `Victory sound` | P1 finish and champion screen |

The five short cues live in `assets/sounds/sfx/`: `lights_beep`, `lights_go`,
`ui_click`, `ui_hover` and `radio_blip`. They are the original synthesised
placeholders and are intentionally left as they were.

`event_alert` and `finish_flag` are still referenced by legacy race code but
have no matching files yet; they stay silent until you add them.

## Loading screen and first song

The loading screen (the splash) lasts about 7.6 s and plays two layers at
once: the BMW engine drive-by (`engine_loop`, left to right while the car
crosses the screen) and the `loading_screen` layer, which is the one you hear.
Those two, plus the `transition` sting, are decoded before the splash
appears, so they start with the animation instead of arriving after the car
has gone. The loading-screen file has ~3.2 s of near-silence at its head
(`SFX_TRIM`), which is skipped so the music is audible during the splash; it
is cut with a short fade when the splash ends. The `transition` sting plays
as the main menu appears, the background playlist starts one second later as
the sting fades out, and a small "now playing" card in the top-right corner
names each new song for ~1.8 s. Music never plays during the loading screen.

The end-of-race crowd (`crowd_cheer`, a 16 s file) is cut to about 4 s with a
fade on the race, results and champion screens, and it is stopped at once when
you leave for the next race.

## Mix

Volumes live at the top of `src/gui/sound.py`. The car beds are deliberately
quiet (`ENGINE_VOLUME = 0.04`, `OTHER_CARS_VOLUME = 0.03`) so the nitro and
fuel cues cut through (`SPLASH_ENGINE_VOLUME = 0.04`,
`SPLASH_LOADING_VOLUME = 0.40`, `TRANSITION_VOLUME = 1.0`). The "Fuel refill"
recording is far quieter than the rest, so it is pre-amplified once (peak
limited, so it never clips) through `SFX_BOOST`. Music and SFX volumes are
adjusted live from the main-menu SOUND OPTIONS panel, or from SOUND OPTIONS in
the in-race pause menu.
