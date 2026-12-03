# Bitstream runtime Mimir pour iCESugar-Pro

Ce bitstream est le premier protocole de calcul reconnu par `FpgaRuntime`. Il
remplace le bitstream echo pour l'utilisation du runtime, sans modifier le banc
de diagnostic `compat_echo`.

Fonctions exposees :

- handshake binaire versionne `1.5` ;
- masque de capacites ;
- produit scalaire signe INT8 avec accumulation INT32 ;
- cache de poids INT8 resident avec commandes `LOAD` et `EXEC` ;
- matrice INT8 residente `8x64` avec huit accumulateurs en parallele ;
- vecteurs de 1 a 64 elements ;
- commande LED RGB integree avec liste de couleurs fixe, reponse ACK/NACK et
  bail materiel de 1 a 5 secondes ;
- 98 E/S numeriques LVCMOS33 sur les connecteurs P2 a P6, avec sortie haute
  impedance par defaut et bail materiel de 1 a 5 secondes.

Le runtime Mimir expose `Mimir.FPGA.set_rgb_led(color, lease_seconds)` aux
scripts Lua. Cette action est refusee par defaut et demande
`MIMIR_FPGA_ALLOW_RGB_LED=1`. Les GPIO sont adressees par connecteur et nom de
pastille du brochage officiel, par exemple `Mimir.FPGA.write_gpio("P3", "T6", 1, 2)`.
Les sorties sont limitees a 0/3,3 V et exigent `MIMIR_FPGA_ALLOW_GPIO=1`;
elles reviennent automatiquement en haute impedance a l'expiration du bail.
Les broches d'alimentation ne sont jamais GPIO; le connecteur P1 n'expose aucun
signal FPGA selon le brochage officiel. Aucun PWM ni protocole de bus n'est
encore fourni.

Le brochage de reference est le [pin map officiel iCESugar-Pro](https://github.com/wuxx/icesugar-pro/blob/master/doc/iCESugar-pro-pinmap.png).

Le runtime exige simultanement l'identite USB `1d50:602b`, une serie commencant
par `0710`, un tty accessible et une reponse de capacites valide. L'ancien echo,
une autre carte ou un protocole de version majeure differente sont refuses.

## Transport JTAG via DAPLink

Le bitstream expose aussi un registre utilisateur ECP5 `USER1` (instruction IR
`0x02`) pour transporter les octets du meme protocole Mimir. Le registre DR fait
32 bits. A la capture, les bits `[31:16]` valent `0x4d4a`, `[15:10]` donnent la
version de boite aux lettres `1`, le bit `9` indique que l'hote peut envoyer un
octet, le bit `8` indique une reponse disponible et `[7:0]` contient cet octet.
Lors de la mise a jour, l'hote place l'octet sortant dans `[7:0]`, met `[8]` a
`1` pour le valider, et met `[9]` a `1` pour acquitter une reponse.

Le runtime conserve l'iCELink serie par defaut. Le chemin JTAG est opt-in car le
scan DAPLink precedent n'a pas detecte l'IDCODE ECP5 `0x41111043` et a bloque le
voyant du board. Pour le demander explicitement, configurer
`MIMIR_FPGA_TRANSPORT=jtag` et `MIMIR_FPGA_ALLOW_JTAG=1`; OpenOCD doit etre dans
`PATH` ou son chemin peut etre donne dans `MIMIR_FPGA_OPENOCD`. Le runtime cible
le DAPLink `0d28:0204` dont le numero de serie commence par `0700`, a 100 kHz,
sans piloter les lignes reset. Le registre firmware ne peut pas reparer un
chemin JTAG materiel qui retourne encore « all ones »; ce transport ne doit pas
etre active sur le board tant que son scan TAP n'est pas stable.

## Construire et programmer

```bash
make -C fpga/icesugar-pro/mimir_runtime
cp fpga/icesugar-pro/mimir_runtime/mimir_runtime.bit /run/media/$USER/iCELink/
sync
```

La synthese du noyau matriciel mesure une Fmax de 64,35 MHz pour l'horloge
contrainte a 25 MHz. Elle utilise 11 des 28 blocs `MULT18X18D` disponibles.

## Valider sur la carte

```bash
./bin/mimir_fpga_benchmark \
  --serial /dev/serial/by-id/usb-MuseLab_DAPLink_CMSIS-DAP_0710*-if01 \
  --runtime-protocol \
  --iterations 3
```

Le test valide le handshake puis compare les accumulateurs FPGA et CPU pour des
vecteurs de 1, 7, 32 et 64 elements. Il charge ensuite 64 poids une seule fois,
execute dix entrees distinctes et compare chaque resultat au CPU. Le glob du tty
doit etre resolu par le shell vers un seul chemin.

Le registre JTAG peut etre verifie en simulation sans carte avec
`make -C fpga/icesugar-pro/mimir_runtime test-jtag`. La programmation du
bitstream ne lance aucun scan JTAG sur le board.

Mesure reelle a 115200 bauds pour 64 elements :

| Mode | Mediane |
| --- | ---: |
| `DOT8`, entree et poids transmis | 12,97 ms |
| `EXEC`, poids deja residents | 7,05 ms |

La residence apporte `1,84x` sur ce transport. Elle ne rend toutefois pas un
vecteur isole rentable face au CPU ; le vote de couche FPGA reste donc desactive.

Pour une matrice residente `8x64`, les huit lignes sont calculees en parallele :

| Mode | Mediane |
| --- | ---: |
| Huit commandes `DOT8` | 103,99 ms |
| Une commande `MVEC`, huit sorties | 10,01 ms |

Le gain mesure est de `10,39x` face aux huit commandes separees. Les dix vecteurs
du benchmark et leurs 80 sorties ont ete compares exactement aux accumulateurs
CPU. Cette mesure confirme que la bonne direction est d'augmenter le nombre de
sorties traitees par transfert, et non d'offloader des produits scalaires isoles.

Ce noyau prouve le calcul sur le FPGA, mais n'est pas vote comme une couche
`Linear` : le contrat actuel de `Linear` est FP32 et le transport UART rendrait
le streaming couche par couche plus lent que CPU. Le prochain noyau de production
doit conserver une matrice de poids et un sous-graphe complet dans la SDRAM du
FPGA, puis amortir le transport sur plusieurs sorties ou plusieurs couches.