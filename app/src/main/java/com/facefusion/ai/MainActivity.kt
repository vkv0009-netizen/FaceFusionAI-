
private suspend fun copyModels(
    context: Context,
    folder: Uri,
    names: Set<String>
): Pair<Set<String>, String> = withContext(Dispatchers.IO) {

    val source = DocumentFile.fromTreeUri(context, folder)
        ?: return@withContext emptySet<String>() to
            "Cannot access the selected models folder."

    val modelDirectory = File(context.filesDir, "models")

    if (!modelDirectory.exists() && !modelDirectory.mkdirs()) {
        return@withContext emptySet<String>() to
            "Could not create the app models folder."
    }

    val copied = mutableSetOf<String>()
    val errors = mutableListOf<String>()

    for (name in names) {
        val document = source.findFile(name)

        if (document == null) {
            errors.add("$name: not found")
            continue
        }

        try {
            val destination = File(modelDirectory, name)

            context.contentResolver.openInputStream(document.uri).use { input ->
                if (input == null) {
                    throw IllegalStateException("Cannot read model file")
                }

                destination.outputStream().use { output ->
                    input.copyTo(output)
                }
            }

            if (destination.exists() && destination.length() > 0L) {
                copied.add(name)
            } else {
                errors.add("$name: copied file is empty")
            }

        } catch (e: Exception) {
            errors.add("$name: ${e.message ?: "Copy failed"}")
        }
    }

    val requiredMissing = modelSpecs
        .filter { it.required && it.name !in copied }
        .map { it.name }

    val summary = buildString {
        append("${copied.size} model file(s) copied.")

        if (requiredMissing.isNotEmpty()) {
            append("\nRequired models missing: ")
            append(requiredMissing.joinToString())
        }

        if (errors.isNotEmpty()) {
            append("\n")
            append(errors.joinToString("\n"))
        }
    }

    copied to summary
}

@Composable
private fun MediaCard(
    title: String,
    subtitle: String,
    uri: Uri?,
    isVideo: Boolean,
    onClick: () -> Unit
) {
    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick),
        color = Panel,
        shape = RoundedCornerShape(20.dp),
        border = BorderStroke(1.dp, Color(0xFF35315F))
    ) {
        Column(
            Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(
                        title,
                        fontWeight = FontWeight.Bold,
                        fontSize = 17.sp
                    )
                    Text(
                        subtitle,
                        color = Muted,
                        fontSize = 11.sp
                    )
                }

                Icon(
                    Icons.Default.AddPhotoAlternate,
                    contentDescription = "Choose media",
                    tint = Purple
                )
            }

            if (uri != null) {
                if (isVideo) {
                    VideoPreview(uri)
                } else {
                    AsyncImage(
                        model = uri,
                        contentDescription = title,
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(max = 260.dp)
                            .clip(RoundedCornerShape(14.dp)),
                        contentScale = ContentScale.Fit
                    )
                }
            } else {
                Box(
                    Modifier
                        .fillMaxWidth()
                        .height(125.dp)
                        .clip(RoundedCornerShape(14.dp))
                        .background(Panel2),
                    contentAlignment = Alignment.Center
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Icon(
                            Icons.Default.AddPhotoAlternate,
                            null,
                            tint = Muted,
                            modifier = Modifier.size(32.dp)
                        )
                        Spacer(Modifier.height(5.dp))
                        Text("Tap to choose", color = Muted, fontSize = 12.sp)
                    }
                }
            }
        }
    }
}

@Composable
private fun VideoPreview(uri: Uri) {
    val context = LocalContext.current

    val player = remember(uri) {
        ExoPlayer.Builder(context).build().apply {
            setMediaItem(MediaItem.fromUri(uri))
            prepare()
            playWhenReady = false
        }
    }

    DisposableEffect(player) {
        onDispose {
            player.release()
        }
    }

    AndroidView(
        factory = { viewContext ->
            PlayerView(viewContext).apply {
                this.player = player
                useController = true
            }
        },
        update = {
            it.player = player
        },
        modifier = Modifier
            .fillMaxWidth()
            .height(220.dp)
            .clip(RoundedCornerShape(14.dp))
    )
}
